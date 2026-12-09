"""Export the data the JavaScript G2P (docs/demo/g2p) needs, straight from the Python packages it mirrors:
PyThaiTTS FastThaiG2P (Apache-2.0, incl. its vendored tltk th2ipa) and PyThaiNLP (Apache-2.0).
Run with the venv that has pythainlp==5.4.1 and pythaitts==1.0.0 installed."""
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/demo/g2p/data"
os.makedirs(OUT, exist_ok=True)

from pythainlp.corpus.common import thai_words  # noqa: E402
from pythainlp.tokenize import tcc_p  # noqa: E402
import importlib  # noqa: E402
T = importlib.import_module("pythaitts.pretrained.fastthaig2p._th2ipa")
E = importlib.import_module("pythaitts.pretrained.fastthaig2p.en_g2p")
N = importlib.import_module("pythaitts.pretrained.fastthaig2p.normalizer")
from pythaitts.pretrained.fastthaig2p._data import data_path  # noqa: E402


def w(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(text)
    print(name, os.path.getsize(os.path.join(OUT, name)))


w("fastthai_words.txt", open(data_path("dict.txt"), encoding="utf-8").read())
w("ipa.json", json.dumps(json.load(open(data_path("ipa.json"), encoding="utf-8")), ensure_ascii=False, separators=(",", ":")))
# PyThaiNLP's default dictionary (only used to expand ๆ) is shipped as a diff against FastThaiG2P's list
_fast = set(open(data_path("dict.txt"), encoding="utf-8").read().splitlines()) - {""}
_py = set(thai_words())
w("pythainlp_diff.json", json.dumps({"add": sorted(_py - _fast), "remove": sorted(_fast - _py)}, ensure_ascii=False))
tables = {k: getattr(N, k) for k in ("THAI_DIGITS", "THAI_NUMERAL_MAP", "LETTER_TO_THAI", "ABBREVIATIONS", "SYMBOLS",
                                       "ENGLISH_ABBREVS", "UNITS")}
tables["SPELL_OUT_ACRONYMS"] = sorted(N._SPELL_OUT_ACRONYMS)
tables["SHORT_ENGLISH_WORDS"] = sorted(N._SHORT_ENGLISH_WORDS)
tables["TCC"] = tcc_p._RE_TCC
tables["EN_IPA_DICT"] = E._EN_IPA_DICT
w("tables.json", json.dumps(tables, ensure_ascii=False, separators=(",", ":")))
# tltk: syllable patterns in their original order, dictionary, syllable trigram counts, pronunciation trigrams
tltk = {"PRON": [[f, list(p)] for f, p in T.PRON.items()], "TDICT": list(T.TDICT.keys()),
        "STABLE": {k: dict(v) for k, v in T.stable.items()}, "AK": dict(T.AK)}
w("tltk.json", json.dumps(tltk, ensure_ascii=False, separators=(",", ":")))
# fields are separated by U+0001 because some syllable keys are a literal tab
assert not any(("\x01" in x or "\n" in x) for k in T.TriCount for x in k)
w("tltk_tri.tsv", "\n".join(f"{a}\x01{b}\x01{c}\x01{n}" for (a, b, c), n in T.TriCount.items()))
w("tltk_phs.tsv", open(data_path("fallback", "PhSTrigram.sts"), encoding="cp874").read())
