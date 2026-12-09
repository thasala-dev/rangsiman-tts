"""Rangsiman TTS phoneme frontend.

Thai text -> normalize_thai -> FastThaiG2P (PyThaiTTS, Apache-2.0) IPA with tones -> phoneme units ->
one "carrier" character per unit. The carriers are code points of the Supertonic-3 character table
that are valid, unchanged by the runtime's NFKD/cleanup, and were never trained (Tamil/Telugu letters,
which Supertonic-3 does not speak). Rangsiman TTS learned new embeddings for exactly these rows,
so the stock `supertonic` runtime can take the encoded string as ordinary text.

    from rangsiman_g2p import thai_to_phonemes
    tts.synthesize(thai_to_phonemes("สวัสดีครับ"), voice_style=..., lang="na", speed=1.0)
"""

import json
import os
import re
import unicodedata

# ---------------------------------------------------------------- phoneme inventory
# (unit, Latin/Thai char whose embedding initializes the new row)
CONSONANTS = [("p", "p"), ("pʰ", "p"), ("b", "b"), ("t", "t"), ("tʰ", "t"), ("d", "d"), ("k", "k"), ("kʰ", "k"),
              ("ʔ", "'"), ("t͡ɕ", "c"), ("t͡ɕʰ", "c"), ("m", "m"), ("n", "n"), ("ŋ", "ŋ"), ("f", "f"), ("s", "s"),
              ("h", "h"), ("r", "r"), ("l", "l"), ("w", "w"), ("j", "j")]
FINALS = [("p̚", "p"), ("t̚", "t"), ("k̚", "k")]
VOWELS = [("a", "a"), ("aː", "a"), ("i", "i"), ("iː", "i"), ("u", "u"), ("uː", "u"), ("e", "e"), ("eː", "e"),
          ("o", "o"), ("oː", "o"), ("ɛ", "e"), ("ɛː", "e"), ("ɔ", "ɔ"), ("ɔː", "ɔ"), ("ɯ", "u"), ("ɯː", "u"),
          ("ɤ", "o"), ("ɤː", "o"), ("ia̯", "i"), ("ɯa̯", "u"), ("ua̯", "u")]
TONES = [("˧", "า"), ("˨˩", "่"), ("˥˩", "้"), ("˦˥", "๊"), ("˩˩˦", "๋")]  # mid low falling high rising
UNITS = CONSONANTS + FINALS + VOWELS + TONES

# English/IPA leftovers from code-switched words -> closest Thai unit
FOLD = {"ɹ": "r", "ɾ": "r", "ʃ": "t͡ɕʰ", "ʒ": "t͡ɕ", "d͡ʒ": "t͡ɕ", "t͡ʃ": "t͡ɕʰ", "θ": "tʰ", "ð": "d", "v": "w",
        "z": "s", "g": "k", "ɡ": "k", "æ": "ɛ", "ə": "ɤ", "ʌ": "a", "ɪ": "i", "ʊ": "u", "ɒ": "ɔ", "ɑ": "aː",
        "ɜ": "ɤː", "x": "kʰ", "c": "t͡ɕ", "y": "j", "ɐ": "a", "ɝ": "ɤː", "ɚ": "ɤ"}

_TOKEN_RE = None
_CODES = None
_G2P = None
CARRIER_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rangsiman_phonemes.json")


def _token_re():
    global _TOKEN_RE
    if _TOKEN_RE is None:
        keys = sorted({u for u, _ in UNITS} | set(FOLD), key=len, reverse=True)
        _TOKEN_RE = re.compile("|".join(re.escape(k) for k in keys) + r"|ː|.", re.S)
    return _TOKEN_RE


def ipa_units(ipa):
    """IPA string from FastThaiG2P -> list of words, each a list of units (unknown symbols dropped)."""
    known = {u for u, _ in UNITS}
    words = []
    for w in re.split(r"[\s/]+", ipa):
        w = w.replace(".", "")
        if not w:
            continue
        out = []
        for m in _token_re().finditer(w):
            t = m.group(0)
            if t == "ː" and out and out[-1] + "ː" in known:  # length mark after a folded vowel
                out[-1] += "ː"
                continue
            t = FOLD.get(t, t)
            if t in known:
                out.append(t)
        if out:
            words.append(out)
    return words


def carriers(indexer=None):
    """unit -> carrier character. Fixed by rangsiman_phonemes.json once created."""
    global _CODES
    if _CODES is None:
        if os.path.exists(CARRIER_FILE):
            _CODES = json.load(open(CARRIER_FILE, encoding="utf-8"))["units"]
        else:
            _CODES = build_carriers(indexer)
    return _CODES


def build_carriers(indexer):
    """Pick untrained, runtime-stable letters: Tamil, then Telugu (Supertonic-3 speaks neither)."""
    cand = []
    for lo, hi in ((0x0B80, 0x0BFF), (0x0C00, 0x0C7F)):
        for cp in range(lo, hi + 1):
            ch = chr(cp)
            if indexer[cp] == -1 or unicodedata.normalize("NFKD", ch) != ch:
                continue
            if not unicodedata.category(ch).startswith("L"):
                continue
            cand.append(ch)
    assert len(cand) >= len(UNITS), (len(cand), len(UNITS))
    return {u: c for (u, _), c in zip(UNITS, cand)}


def g2p():
    global _G2P
    if _G2P is None:
        from pythaitts.pretrained.fastthaig2p.g2p import G2P
        _G2P = G2P()
    return _G2P


def thai_to_phonemes(text, normalize=True):
    """Thai text -> carrier string for Rangsiman TTS (words separated by spaces)."""
    if normalize:
        from thai_frontend import normalize_thai
        text = normalize_thai(text)
    codes = carriers()
    words = ipa_units(g2p().convert(text))
    return " ".join("".join(codes[u] for u in w) for w in words)


def phonemes_to_ipa(s):
    inv = {c: u for u, c in carriers().items()}
    return " ".join("".join(inv.get(ch, "?") for ch in w) for w in s.split())


def save_carriers(indexer):
    codes = build_carriers(indexer)
    init = {u: i for u, i in UNITS}
    json.dump({"note": "Rangsiman TTS phoneme carriers: unit -> Supertonic-3 input character",
               "g2p": "pythaitts FastThaiG2P (Apache-2.0)",
               "units": codes, "init_from": init},
              open(CARRIER_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return codes
