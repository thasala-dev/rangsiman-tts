"""Dictionary pronunciation vs the rule-based reader (TLTK rules, as FastThaiG2P's fallback) for every word in the corpus.
Words where the two differ, most frequent first, with what the audio audit heard. Input for the hand review.

    python kokoro_th/audit_dict.py kokoro_th/data kokoro_th/audit
"""
import collections
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import th_text as X  # noqa: E402
from audit_labels import INV, split, words  # noqa: E402


def cnt(ts):
    c, ex = collections.Counter(), {}
    for t in ts:
        for w, _, _ in words(t)[1]:
            c[w] += 1
            ex.setdefault(w, t[:60])
    return c, ex


def rule(w):
    from pythaitts.pretrained.fastthaig2p.fallback import fallback_g2p
    try:
        return w, [u for g in X.ipa_units(fallback_g2p(w)) for u in X.word_tokens(g)]
    except Exception:  # noqa: BLE001
        return w, None


if __name__ == "__main__":
    T = [json.loads(l)["text"] for l in open(sys.argv[1] + "/manifest.jsonl", encoding="utf-8")]
    with Pool(6) as p:
        X.tokenize("ก")
        C, E = collections.Counter(), {}
        for c, ex in p.imap_unordered(cnt, [T[k::24] for k in range(24)]):
            C.update(c)
            E.update(ex)
        R = dict(p.imap_unordered(rule, list(C), chunksize=50))
    D, A = X.g2p()._ipa, json.load(open(sys.argv[2] + "/audit.json"))
    out = []
    for w, n in C.most_common():
        d = [u for g in X.ipa_units(D[w]) for u in X.word_tokens(g)] if w in D else None
        r = R[w]
        if d is None or r is None or d == r:
            if d is None:
                out.append(dict(w=w, n=n, kind="not in dictionary", dic="", rule=" ".join(r or []), ex=E[w]))
            continue
        k = "other"
        if len(d) == len(r):
            s = [(split(a), split(b)) for a, b in zip(d, r) if a != b]
            if all(a[1] is not None and b[1] is not None and a[0].replace("ː", "") == b[0].replace("ː", "") for a, b in s):
                k = "tone" if any(a[1] != b[1] for a, b in s) else "length"
        out.append(dict(w=w, n=n, kind=k, dic=" ".join(d), rule=" ".join(r), ex=E[w]))
    for o in out:
        o["heard"] = [f"{t}{k[len(o['w']):]}:{v['label']}>{v['heard']}" if t == "T" else f"{t}{k[len(o['w']):]}:{v['label']}{v['ms']}ms" for t, q in (("T", "tone"), ("L", "length"))
                      for k, v in A[q].items() if k.rsplit("#", 1)[0] == o["w"] and v["gap"] > .15]
    json.dump(out, open(sys.argv[2] + "/dict_diff.json", "w"), ensure_ascii=False, indent=0)
    print("word types", len(C), "differ", collections.Counter(o["kind"] for o in out), "tokens", {k: sum(o["n"] for o in out if o["kind"] == k) for k in ("tone", "length", "other", "not in dictionary")}, "of", sum(C.values()))
    for k, m in (("tone", 170), ("length", 90), ("not in dictionary", 50)):
        print("=====", k)
        for o in [o for o in out if o["kind"] == k][:m]:
            print(o["w"], o["n"], "|", o["dic"], "|", o["rule"], *o["heard"], sep=" ")
