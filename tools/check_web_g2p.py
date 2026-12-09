"""Check that the JavaScript G2P in docs/demo/g2p gives exactly the Python front end's phonemes.

Writes the Python reference for a list of sentences, then runs tools/check_web_g2p.mjs (Node 20+) on it:

    python tools/check_web_g2p.py data/porjai/val.jsonl [more.jsonl ...]

Each JSONL line needs a "thai" or "text" field (Thai text). Sentences are processed in order in both languages because the
tltk fallback keeps statistics that change as it runs.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rangsiman_g2p import carriers, g2p, ipa_units  # noqa: E402
from thai_frontend import normalize_thai  # noqa: E402

_BREAK = re.compile(r"[\n.!?。…]+|[,;:]\s+|\s{2,}|ฯลฯ")


def thai_phrases(text, max_chars=120):  # same as the demo's phrase splitter
    out = []
    for part in _BREAK.split(text):
        part = part.strip()
        if not part:
            continue
        cur = ""
        for w in part.split():
            if cur and len(cur) + 1 + len(w) > max_chars:
                out.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}" if cur else w
        if cur:
            out.append(cur)
    return out


def main():
    sents = []
    for f in sys.argv[1:]:
        for line in open(f, encoding="utf-8"):
            j = json.loads(line)
            sents.append(j.get("thai") or j.get("text") or "")
    codes = carriers()
    ref = []
    for s in sents:
        ph = []
        for p in thai_phrases(s):
            words = ipa_units(g2p().convert(normalize_thai(p)))
            x = " ".join("".join(codes[u] for u in w) for w in words)
            if x.strip():
                ph.append(x)
        ref.append(ph)
    with tempfile.TemporaryDirectory() as d:
        sp, rp = os.path.join(d, "sents.json"), os.path.join(d, "ref.json")
        json.dump(sents, open(sp, "w"), ensure_ascii=False)
        json.dump(ref, open(rp, "w"), ensure_ascii=False)
        sys.exit(subprocess.call(["node", os.path.join(ROOT, "tools", "check_web_g2p.mjs"), sp, rp]))


if __name__ == "__main__":
    main()
