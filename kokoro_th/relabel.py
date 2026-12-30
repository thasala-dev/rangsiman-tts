"""New training labels for the same clips: <old data> -> <new data> (audio and pitch are shared by link).
Leaves out clips with other scripts or a hopeless alignment, and clips containing a test sentence.
    nice -n 10 python kokoro_th/relabel.py kokoro_th/data kokoro_th/data2
"""
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import choose_pron as P  # noqa: E402
import th_text as X  # noqa: E402

TEST = "/work/rts/thai_test/sentences_80.txt"
key = lambda s: re.sub(r"[\s.,!?ๆ\"'“”\-]", "", s)  # noqa: E731


def old(i):
    r = P.rows[i]
    full = [0, *r["ids"], 0]
    return P.vit(np.asarray(P.post[r["pos"]: r["pos"] + r["T"]][:, P.cls(full)], np.float64), False)[1] / r["T"]


def main():
    d, o = sys.argv[1:3]
    os.makedirs(o, exist_ok=True)
    X.tokenize("ก")
    P.init()
    with Pool(8, initializer=P.init) as p:
        A = p.map(P.align, range(len(P.rows)), chunksize=60)
        S = np.array(p.map(old, range(len(P.rows)), chunksize=60))
    N = np.array([a[4] if a[1] is not None else np.nan for a in A])
    ch = np.array([a[1] is not None and a[1] != r["ids"] for a, r in zip(A, P.rows)])
    print("labels changed in", int(ch.sum()), "clips; fit per frame, changed clips: old", round(float(S[ch].mean()), 4), "new", round(float(N[ch].mean()), 4),
          "| better in", round(float((N[ch] > S[ch]).mean()), 3), flush=True)
    test = [key(l) for l in open(TEST, encoding="utf-8") if l.strip()]
    cer = {r["n"]: r for r in map(json.loads, open(d + "/cer_medium.jsonl", encoding="utf-8"))}
    lim = np.nanpercentile(N, 1.5)
    rows, dur, cm, why = [], [], [], dict(script=0, fit=0, test=0)
    for i, r in enumerate(P.rows):
        k = "script" if A[i][1] is None else "fit" if N[i] < lim else "test" if any(len(t) > 12 and t in key(r["text"]) for t in test) else None
        if k:
            why[k] += 1
            continue
        cm.append(cer[i] | dict(n=len(rows)))
        rows.append(r | dict(ids=A[i][1]))
        dur.append(A[i][3])
    assert all(sum(x) == r["T"] and len(x) == len(r["ids"]) + 2 and min(x) >= 1 for x, r in zip(dur, rows))
    for n, v in (("manifest.jsonl", rows), ("cer_medium.jsonl", cm)):
        with open(f"{o}/{n}", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in v)
    json.dump(dur, open(o + "/durations.json", "w"))
    for n in ("wav.i16", "f0.f32"):
        if not os.path.lexists(f"{o}/{n}"):
            os.symlink(os.path.abspath(f"{d}/{n}"), f"{o}/{n}")
    flat = lambda D: float(np.mean([n == 1 for r, x in D for t, n in zip([0] + r["ids"] + [0], x) if t >= 178]))  # noqa: E731
    print("left out", why, "kept", len(rows), {s: sum(r["split"] == s for r in rows) for s in ("train", "val")}, "tokens stuck at one frame", round(flat(zip(rows, dur)), 4))


if __name__ == "__main__":
    main()
