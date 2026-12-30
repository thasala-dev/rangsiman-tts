"""Which words does the teacher say with another tone or vowel length than the dictionary gives?

Every syllable of the training clips -> pitch contour (5 points, semitones) and rhyme length. Two linear models explain
them from tone (or vowel length) and context: neighbouring tones and pitch, place in the phrase, speaking rate, voice.
For each word the label is then swapped and the likelihoods summed over all its occurrences.

    nice -n 10 python kokoro_th/audit_labels.py --data kokoro_th/data --out kokoro_th/audit --workers 5
"""
import argparse
import collections
import json
import os
import re
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import th_text as X  # noqa: E402
from common import Cache  # noqa: E402

TONES = [t for t, _ in X.TONES]
NAME = ["mid", "low", "fall", "high", "rise"]
SON, STOP = {"m", "n", "ŋ", "j", "w"}, {"p̚", "t̚", "k̚", "ʔ"}
INV = {v: k for k, v in X.IDS.items()}


def split(u):
    for t in sorted(TONES, key=len, reverse=True):
        if u.endswith(t):
            return u[: -len(t)], TONES.index(t)
    return u, None


words = X.words


def syllables(us):
    """Units of one word -> [(vowel index, end of rhyme)]; a sonorant or stop before another vowel opens the next syllable."""
    v = [k for k, u in enumerate(us) if split(u)[1] is not None]
    r = []
    for k in v:
        e = k + 1
        if e < len(us) and (us[e] in {"p̚", "t̚", "k̚"} or (us[e] in SON | {"ʔ"} and e + 1 not in v)):
            e += 1
        r.append((k, e))
    return r


C = None


def work(idx):
    rows, bad = [], 0
    for i in idx:
        r = C.rows[i]
        ids, ws = words(r["text"])
        if ids != r["ids"]:
            bad += 1
            continue
        us, e = [INV.get(t, "") for t in ids], np.cumsum([0] + r["dur"])
        f = np.array(C.f0[2 * r["pos"]: 2 * (r["pos"] + r["T"])])
        rate = np.mean([n for t, n in zip(ids, r["dur"][1:-1]) if t not in X.PAUSE_IDS])
        s = []
        for w, a, b in ws:
            sy = syllables(us[a:b])
            for q, (k, z) in enumerate(sy):
                p0, p1 = e[1 + a + k], e[1 + a + z]
                x = f[2 * p0: 2 * p1]
                t = np.where(x > 50)[0]
                y = None if len(t) < 5 else np.interp(np.linspace(t[0], t[-1], 5), t, 12 * np.log2(x[t]))
                base, tone = split(us[a + k])
                coda = us[a + k + 1] if z > k + 1 else ""
                nx = ids[a + z] if a + z < len(ids) else 0
                s.append(dict(w=w, q=q, n=len(sy), y=y, tone=tone, base=base, coda=coda, d=p1 - p0, last=nx in X.PAUSE_IDS,
                              onset=us[a + k - 1] if k else "", at=p0 / r["T"]))
        voiced = [v["y"].mean() for v in s if v["y"] is not None]
        if len(voiced) < 5:
            continue
        m = float(np.median(voiced))
        for k, v in enumerate(s):
            pv, nx = s[k - 1] if k else None, s[k + 1] if k + 1 < len(s) else None
            rows.append(v | dict(spk=r["spk"], m=m, rate=rate, clip=i,
                                 pt=5 if pv is None or pv["last"] else pv["tone"], nt=5 if nx is None or v["last"] else nx["tone"],
                                 pe=0.0 if pv is None or pv["y"] is None else float(pv["y"][-1] - m)))
    return rows, bad


def onehot(v, n):
    return np.eye(n)[np.asarray(v, int)]


def fit(A, Y, keep):
    B = np.linalg.solve(A[keep].T @ A[keep] + 1.0 * np.eye(A.shape[1]), A[keep].T @ Y[keep])
    R = Y - A @ B
    S = np.atleast_2d(np.cov(R[keep].T)) + 1e-3 * np.eye(Y.shape[1])
    return B, np.linalg.inv(S)


def main():
    global C
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--min", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C = Cache(a.data, durs=True)
    X.tokenize("ก")
    with Pool(a.workers) as p:
        got = p.map(work, [C.train[k: k + 200] for k in range(0, len(C.train), 200)], chunksize=1)
    rows = [r for g, _ in got for r in g]
    print("syllables", len(rows), "clips whose labels did not reproduce", sum(b for _, b in got), "of", len(C.train), flush=True)
    base = sorted({r["base"].replace("ː", "") for r in rows})
    coda = sorted({r["coda"] for r in rows})

    def context(rs):
        return np.concatenate([onehot([r["spk"] for r in rs], 4), onehot([r["pt"] for r in rs], 6), onehot([r["nt"] for r in rs], 6),
                               np.array([[r["pe"], r["last"], r["at"], r["at"] ** 2, np.log(r["d"]), r["last"] * np.log(r["d"])] for r in rs])], 1)

    res = collections.defaultdict(dict)
    # ---- tone
    rs = [r for r in rows if r["y"] is not None]
    Y = np.stack([r["y"] - r["m"] for r in rs])
    ctx, tone = context(rs), np.array([r["tone"] for r in rs])
    last = np.array([r["last"] for r in rs], float)[:, None]
    lng = np.array([r["d"] >= 6 for r in rs], float)[:, None]
    spk = onehot([r["spk"] for r in rs], 4)

    def design(t):
        o = onehot(t, 5)
        return np.concatenate([o, o * last, o * lng, (o[:, :, None] * spk[:, None]).reshape(len(o), -1), ctx], 1)

    key = np.array([f"{r['w']}#{r['q']}" for r in rs])
    uk, ki = np.unique(key, return_inverse=True)
    cnt = np.bincount(ki)
    keep = np.ones(len(rs), bool)
    for _ in range(3):  # fit, then drop the words whose label looks wrong, and fit again
        B, P = fit(design(tone), Y, keep)
        LL = np.stack([-0.5 * np.einsum("ij,jk,ik->i", D, P, D) for t in range(5) for D in [Y - design(np.full(len(rs), t)) @ B]], 1)
        W = np.stack([np.bincount(ki, LL[:, t]) for t in range(5)], 1) / cnt[:, None]
        lab = np.array([collections.Counter(tone[ki == k]).most_common(1)[0][0] for k in range(len(uk))]) if _ == 0 else lab
        gap = W.max(1) - W[np.arange(len(uk)), lab]
        keep = ~((gap > 0.15) & (cnt >= a.min))[ki]
    conf = np.zeros((5, 5), int)
    big = cnt >= a.min
    for l, b in zip(lab[big], W[big].argmax(1)):
        conf[l, b] += 1
    print("words with >=", a.min, "examples:", int(big.sum()), "\nlabel (rows) vs what the pitch says (columns)", NAME)
    for n, c in zip(NAME, conf):
        print(f"{n:5}", c.tolist())
    sp = np.array([r["spk"] for r in rs])
    for k in np.where(big)[0]:
        b = int(W[k].argmax())
        if b == lab[k]:
            continue
        m = ki == k
        D = LL[m, b] - LL[m, lab[k]]
        vo = [float(D[sp[m] == s].mean()) for s in range(4) if (sp[m] == s).sum() >= 3]
        res[uk[k]].update(n=int(cnt[k]), label=NAME[lab[k]], heard=NAME[b], gap=round(float(D.mean()), 3), z=round(float(D.mean() / (D.std() / len(D) ** .5 + 1e-6)), 1),
                          voices=f"{sum(v > 0 for v in vo)}/{len(vo)}", contour=np.median(Y[m], 0).round(1).tolist())
    # ---- vowel length (pairs a/aː, i/iː ... only)
    rs2 = [r for r in rows if "a̯" not in r["base"]]
    y2 = np.log(np.array([r["d"] for r in rs2], float))[:, None]
    L = np.array(["ː" in r["base"] for r in rs2], int)
    cd = onehot([coda.index(r["coda"]) for r in rs2], len(coda))
    rest = np.concatenate([onehot([base.index(r["base"].replace("ː", "")) for r in rs2], len(base)), onehot([r["spk"] for r in rs2], 4), onehot([r["tone"] for r in rs2], 5),
                           np.array([[r["last"], np.log(r["rate"]), r["q"] == r["n"] - 1, r["n"] == 1, r["n"] == 2] for r in rs2], float)], 1)

    def dl(l):
        l = l[:, None].astype(float)
        return np.concatenate([l, l * cd, cd, rest], 1)

    k2, i2 = np.unique(np.array([f"{r['w']}#{r['q']}" for r in rs2]), return_inverse=True)
    c2 = np.bincount(i2)
    keep = np.ones(len(rs2), bool)
    lb = np.round(np.bincount(i2, L) / c2).astype(int)
    for _ in range(3):
        B, P = fit(dl(L), y2, keep)
        l2 = np.stack([-0.5 * P[0, 0] * (y2 - dl(np.full(len(rs2), t)) @ B)[:, 0] ** 2 for t in (0, 1)], 1)
        w2 = np.stack([np.bincount(i2, l2[:, t]) for t in (0, 1)], 1) / c2[:, None]
        g2 = w2[np.arange(len(k2)), 1 - lb] - w2[np.arange(len(k2)), lb]
        keep = ~((g2 > 0.05) & (c2 >= a.min))[i2]
    print("length model: long/short ratio", round(float(np.exp(B[0, 0] + B[1:1 + len(coda), 0].mean())), 2), "residual sd", round(float(P[0, 0] ** -.5), 3))
    len_out = {k2[k]: dict(n=int(c2[k]), label=["short", "long"][lb[k]], gap=round(float(g2[k]), 3), ms=int(25 * np.exp(np.median(y2[i2 == k])))) for k in np.where((c2 >= a.min) & (g2 > 0))[0]}
    ipa = {k: X.fix().pron(k.rsplit("#", 1)[0]) for k in {*res, *len_out}}
    json.dump(dict(tone={k: v | dict(ipa=ipa[k]) for k, v in res.items()}, length={k: v | dict(ipa=ipa[k]) for k, v in len_out.items()}),
              open(a.out + "/audit.json", "w"), ensure_ascii=False, indent=0)
    print("--- tone, most tokens affected")
    for k, v in sorted(res.items(), key=lambda x: -x[1]["n"] * x[1]["gap"])[:70]:
        print(k, ipa[k], *[f"{q}={v[q]}" for q in ("n", "label", "heard", "gap", "z", "voices", "contour")])
    print("--- length, most tokens affected")
    for k, v in sorted(len_out.items(), key=lambda x: -x[1]["n"] * x[1]["gap"])[:60]:
        print(k, ipa[k], v["n"], v["label"], v["gap"], v["ms"], end=" ; ")


if __name__ == "__main__":
    main()
