"""Thai text -> Kokoro token ids.

th_fix (numbers, abbreviations, word splits, corrected words) -> FastThaiG2P (PyThaiTTS, Apache-2.0) IPA -> one token per consonant, final stop, and vowel+tone.
Keeping the tone on the vowel gives about 3 tokens a syllable, so each token still fits Kokoro's 25 ms frame grid,
and pitch is conditioned on exactly the token that carries it. The new tokens are appended after Kokoro's own 178.
Spaces between Thai phrases become the space token (a possible pause); word boundaries inside a phrase are not marked.
"""
import os
import re
import sys

for _p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), "/work/rts"):
    if os.path.exists(os.path.join(_p, "rangsiman_g2p.py")):
        sys.path.insert(0, _p)
        break
from rangsiman_g2p import CONSONANTS, FINALS, TONES, VOWELS, g2p, ipa_units  # noqa: E402

N_BASE = 178
PUNCT = {",": 3, ".": 4, "!": 5, "?": 6, " ": 16}
_cons = [u for u, _ in CONSONANTS + FINALS]
_vow = [u for u, _ in VOWELS]
_tone = [t for t, _ in TONES]
UNITS = _cons + [v + t for v in _vow for t in _tone]
IDS = {u: N_BASE + i for i, u in enumerate(UNITS)}
N_TOKEN = N_BASE + len(UNITS)
PAUSE_IDS = {0, *PUNCT.values()}

# Kokoro vocabulary symbols whose embeddings start each new row
_INIT = {"pʰ": "pʰ", "tʰ": "tʰ", "kʰ": "kʰ", "t͡ɕ": "ʨ", "t͡ɕʰ": "ʧ", "p̚": "p", "t̚": "t", "k̚": "k", "r": "ɾ",
         "ia̯": "iə", "ɯa̯": "ɯə", "ua̯": "uə"}
_TONE_INIT = {"˧": "→", "˨˩": "↓", "˥˩": "↘", "˦˥": "↗", "˩˩˦": "ˌ"}


def init_symbols(unit):
    """(symbols, tone symbol or None) of Kokoro's own vocabulary to average for a new unit."""
    for v in sorted(_vow, key=len, reverse=True):
        if unit.startswith(v) and unit[len(v):] in _TONE_INIT:
            return _INIT.get(v, v), _TONE_INIT[unit[len(v):]]
    return _INIT.get(unit, unit), None


def word_tokens(units):
    out, last_vowel = [], None
    for u in units:
        if u in _tone:
            if last_vowel is not None:
                out[last_vowel] = out[last_vowel] + u
                last_vowel = None
        else:
            if u in _vow:
                last_vowel = len(out)
            out.append(u)
    out = [u + "˧" if u in _vow else u for u in out]  # code-switched words come without tones
    return out if any(u not in _cons for u in out) else []


_FIX = None


def fix():
    global _FIX
    if _FIX is None:
        from th_fix import Fix
        _FIX = Fix(g2p())
    return _FIX


def words(text):
    """Thai text -> (ids without the surrounding 0 pads, [(word, first token, last token + 1)])."""
    from th_fix import read
    ids, out = [], []
    for part in re.findall(r"[^\s,.!?]+|[\s,.!?]+", read(text)):
        if re.match(r"[\s,.!?]", part):
            p = next((c for c in part if c in "?!.,"), " ")
            if ids and ids[-1] not in PAUSE_IDS:
                ids.append(PUNCT[p])
            elif ids and p != " ":
                ids[-1] = PUNCT[p]
            continue
        for tok in fix().segment(part):
            a = len(ids)
            for w in ipa_units(fix().pron(tok)):
                ids += [IDS[u] for u in word_tokens(w)]
            if len(ids) > a:
                out.append((tok, a, len(ids)))
    while ids and ids[-1] == PUNCT[" "]:
        ids.pop()
    return ids, out


def tokenize(text):
    """Thai text -> list of ids without the surrounding 0 pads."""
    return words(text)[0]


def show(ids):
    inv = {v: k for k, v in IDS.items()} | {v: k for k, v in PUNCT.items()} | {0: "|"}
    return " ".join(inv.get(i, "?") for i in ids)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["ไม้ใหม่ไม่ไหม้ ใครขายไข่ไก่", "วันนี้อากาศดีมาก เราไปเที่ยวทะเลกันเถอะ", "ราคา 1,250 บาท จริงหรือ?"]:
        i = tokenize(s)
        print(s, len(i), show(i))
    print("tokens", N_TOKEN)
