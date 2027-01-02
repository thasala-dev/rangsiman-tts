"""docs/demo/g2p/data/th_fix.json from kokoro_th/th_fix.py, th_pron.json and th_en.json. Bump G2P_VERSION in worker3.js afterwards."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/kokoro_th")
import th_fix as F  # noqa: E402

pron = json.load(open(ROOT + "/kokoro_th/th_pron.json", encoding="utf-8"))
out = dict(UNITS=F.UNITS, ABBR=F.ABBR, LETTER=F.LETTER, DIGIT=F.DIGIT, AFTER=F._AFTER, PRON=pron, E=F.E, TLD=sorted(F._TLD))
json.dump(out, open(ROOT + "/docs/demo/g2p/data/th_fix.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
