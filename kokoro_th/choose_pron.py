"""Let the teacher's audio choose between pronunciations of a word.

Every clip is aligned with its current labels; then each word is re-scored in place (three tokens of context on both sides,
same outer frames) with the dictionary form, the spelling-rule form, and forms with one tone or vowel length changed.
    nice -n 10 python kokoro_th/choose_pron.py kokoro_th/data kokoro_th/audit
"""
import collections
import json
import os
import re
import sys
import time
from multiprocessing import Pool

import numba
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import th_text as X  # noqa: E402
from audit_labels import INV, TONES, split  # noqa: E402

N0, NC = X.N_BASE, X.N_TOKEN - X.N_BASE + 2
cls = lambda ids: np.array([i - N0 + 2 if i >= N0 else 1 for i in ids])  # noqa: E731
D = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else "kokoro_th/data"


@numba.njit(cache=True)
def vit(s, back_on):
    T, L = s.shape
    q = np.full(L, -1e12)
    q[0] = s[0, 0]
    back = np.zeros((T if back_on else 1, L), np.uint8)
    for t in range(1, T):
        for l in range(min(L, t + 1) - 1, -1, -1):
            mv = q[l - 1] if l else -1e12
            if mv > q[l]:
                q[l] = mv + s[t, l]
                if back_on:
                    back[t, l] = 1
            else:
                q[l] = q[l] + s[t, l]
    d = np.zeros(L, np.int64)
    if back_on:
        l = L - 1
        for t in range(T - 1, -1, -1):
            d[l] += 1
            l -= back[t, l]
    return d, q[L - 1]


rows = post = None


def init():
    global rows, post
    rows = [json.loads(l) for l in open(D + "/manifest.jsonl", encoding="utf-8")]
    post = np.memmap(D + "/post.f16", dtype=np.float16, mode="r", shape=(rows[-1]["pos"] + rows[-1]["T"], NC))


def units(ipa):
    return [u for g in X.ipa_units(ipa) for u in X.word_tokens(g)]


def rule(w):
    from pythaitts.pretrained.fastthaig2p.fallback import fallback_g2p
    try:
        return units(fallback_g2p(w))
    except Exception:  # noqa: BLE001
        return []


def variants(us):
    """Same word, one syllable with another tone or vowel length."""
    vow = {v for v, _ in X.VOWELS}
    for k, u in enumerate(us):
        b, t = split(u)
        if t is None:
            continue
        for q in range(5):
            if q != t:
                yield us[:k] + [b + TONES[q]] + us[k + 1:]
        o = b[:-1] if b.endswith("ː") else b + "ː"
        if o in vow:
            yield us[:k] + [o + TONES[t]] + us[k + 1:]


def align(i):
    r = rows[i]
    if re.search("[^\u0e00-\u0e7f\\s0-9.,!?%:;/()'\"“”‘’…–—-]", r["text"]):
        return i, None, None, None, 0.0
    ids, ws = X.words(r["text"])
    full = [0, *ids, 0]
    if len(ids) < 8 or r["T"] < 1.1 * len(full):
        return i, None, None, None, 0.0
    s = np.asarray(post[r["pos"]: r["pos"] + r["T"]][:, cls(full)], np.float64)
    d, sc = vit(s, True)
    return i, ids, ws, d.tolist(), sc / r["T"]


def score(job):
    w, occ, cands = job
    out = []
    for i, ids, a, b, e0, e1, lo, hi in occ:
        r = rows[i]
        P = np.asarray(post[r["pos"] + e0: r["pos"] + e1], np.float64)
        sc = []
        for c in cands:
            t = ids[lo:a] + [X.IDS[u] for u in c] + ids[b:hi]
            sc.append(vit(P[:, cls(t)], False)[1] if len(P) >= len(t) else -1e9)
        out.append((r["spk"], sc))
    return w, cands, out


def main():
    out = sys.argv[2]
    X.tokenize("ก")
    t0 = time.time()
    init()
    with Pool(8, initializer=init) as p:
        A = p.map(align, range(len(rows)), chunksize=60)
        print("aligned", round(time.time() - t0), "s; unusable", sum(a[1] is None for a in A), flush=True)
        json.dump({a[0]: dict(ids=a[1], dur=a[3], score=round(a[4], 4)) for a in A if a[1] is not None}, open(D + "/relabel.json", "w"))
        occ, rng = collections.defaultdict(list), np.random.default_rng(0)
        for i, ids, ws, d, _ in A:
            if ids is None:
                continue
            e = np.cumsum([0] + d)
            for w, a, b in ws:
                lo, hi = max(0, a - 3), min(len(ids), b + 3)
                occ[w].append((i, ids, a, b, int(e[1 + lo]), int(e[1 + hi]), lo, hi))
        n = {w: len(v) for w, v in occ.items()}
        R = dict(zip(occ, p.map(rule, list(occ), chunksize=100)))
        jobs = []
        for w, v in occ.items():
            i, ids, a, b = v[0][:4]
            cur = [INV[t] for t in ids[a:b]]
            c = [cur]
            for x in [R[w], units(X.g2p()._ipa.get(w, "")), *(variants(cur) if n[w] >= 8 else [])]:
                if x and x not in c:
                    c.append(x)
            if len(c) > 1:
                if len(v) > 40:
                    v = [v[k] for k in rng.choice(len(v), 40, replace=False)]
                jobs.append((w, v, c))
        res = []
        for w, c, o in p.imap_unordered(score, jobs, chunksize=20):
            S = np.array([s for _, s in o])
            spk = np.array([s for s, _ in o])
            G = S - S[:, :1]
            m = G.mean(0)
            k = int(m[1:].argmax()) + 1
            rec = lambda k: dict(pron=" ".join(c[k]), gain=round(float(m[k]), 2), won=round(float((G[:, k] > 0).mean()), 2),  # noqa: E731
                                 voices=f"{sum(G[spk == s, k].mean() > 0 for s in range(4) if (spk == s).any())}/{len(set(spk))}")
            res.append(dict(w=w, n=n[w], cur=" ".join(c[0]), best=rec(k), rule=rec(c.index(R[w])) if R[w] in c[1:] else None, is_rule=c[k] == R[w]))
    res.sort(key=lambda r: -r["n"] * max(0, r["best"]["gain"]))
    json.dump(res, open(out + "/choose.json", "w"), ensure_ascii=False, indent=0)
    print("done", round(time.time() - t0), "s; words", len(res), flush=True)


if __name__ == "__main__":
    main()
