"""Thai text frontend for Supertonic-3 (which has no Thai support).

Supertonic-3 cannot read Thai script, but it pronounces Latin-script text in its
supported languages well. This module converts Thai text into syllables
(phonemes plus tone) with tltk, then respells them in the spelling of a
language the model knows:

    scheme="en"     English-like respelling   -> use lang="na" (or "en")
    scheme="id"     Indonesian spelling       -> use lang="id"
    scheme="vi"     Vietnamese spelling WITH tone marks (Thai tone -> Vietnamese tone)
                                              -> use lang="vi"
    scheme="royin"  Royal Thai General System (pythainlp)  -> use lang="na"

Usage:
    from thai_frontend import thai_to_supertonic
    text, lang = thai_to_supertonic("สวัสดีครับ", scheme="vi")
    wav, dur = tts.synthesize(text, voice_style=style, lang=lang)
"""

from __future__ import annotations

import re
import warnings

warnings.filterwarnings("ignore")

# tltk is imported lazily in thai_syllables() so normalize_thai() works without it
from pythainlp.tokenize import word_tokenize  # noqa: E402
from pythainlp.transliterate import romanize  # noqa: E402
from pythainlp.util import num_to_thaiword, thai_digit_to_arabic_digit  # noqa: E402

SCHEME_LANG = {"en": "na", "id": "id", "vi": "vi", "royin": "na"}

# ---------------------------------------------------------------- normalization

_ABBREV = {
    "ฯลฯ": "และอื่นๆ",
    "ฯ": "",
    "พ.ศ.": "พุทธศักราช",
    "ค.ศ.": "คริสต์ศักราช",
    "กทม.": "กรุงเทพมหานคร",
    "ดร.": "ดอกเตอร์",
    "นาย": "นาย",
    "%": " เปอร์เซ็นต์",
    "฿": " บาท",
}


def _number_to_words(m: re.Match) -> str:
    s = m.group(0).replace(",", "").strip()
    if "." in s:
        whole, frac = s.split(".", 1)
        digits = " ".join(num_to_thaiword(int(d)) for d in frac)
        return f"{num_to_thaiword(int(whole))}จุด{digits}"
    return num_to_thaiword(int(s))


def normalize_thai(text: str) -> str:
    text = thai_digit_to_arabic_digit(text)
    for k, v in _ABBREV.items():
        text = text.replace(k, v)
    text = re.sub(r" ?\d[\d,]*(\.\d+)? ?", _number_to_words, text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- G2P (tltk)

_ONSETS = ["khr", "khl", "khw", "phr", "phl", "kr", "kl", "kw", "pr", "pl", "tr",
           "ph", "th", "kh", "ch", "p", "t", "k", "c", "b", "d", "m", "n", "N",
           "l", "r", "w", "j", "f", "s", "h", "?"]
_VOWELS = ["iia", "UUa", "uua", "ia", "Ua", "ua", "aa", "ii", "UU", "uu", "ee",
           "xx", "oo", "OO", "@@", "a", "i", "U", "u", "e", "x", "o", "O", "@"]
_SYL_RE = re.compile(
    r"^(?P<on>" + "|".join(map(re.escape, _ONSETS)) + r")"
    r"(?P<v>" + "|".join(map(re.escape, _VOWELS)) + r")"
    r"(?P<co>N|m|n|p|t|k|j|w)?(?P<tone>[0-4])$"
)


def thai_syllables(text: str) -> list[list[dict] | str]:
    """Return a list of words; each word is a list of syllable dicts,
    or a plain string for punctuation / non-Thai tokens."""
    # Tokenize with pythainlp first (tltk's own segmentation drops syllables in
    # e.g. "เจ็ดสิบเจ็ด"), expand ๆ by repeating the previous word, then run
    # tltk G2P one word at a time.
    out: list = []
    prev = None
    for tok in word_tokenize(normalize_thai(text), keep_whitespace=True):
        if tok.isspace():
            out.append(" ")
            continue
        tok = tok.strip()
        if re.fullmatch(r"[,.!?;:]+", tok):
            out.append(tok[0])
            continue
        if tok == "ๆ":
            if prev:
                out.append(prev)
            continue
        if not re.search(r"[฀-๿]", tok):
            out.append([tok])  # Latin word etc.: pass through
            prev = None
            continue
        import tltk
        ph = tltk.nlp.g2p(tok.replace("ๆ", ""))
        ph = ph.split("<tr/>", 1)[1] if "<tr/>" in ph else ""
        ph = ph.replace("<s/>", "")
        word = []
        for syl in re.split(r"[~'+|]", ph):
            m = _SYL_RE.match(syl.strip())
            if m:
                word.append(m.groupdict())
        if word:
            out.append(word)
            if tok.endswith("ๆ"):
                out.append(word)
            prev = word
    return out


# ---------------------------------------------------------------- respelling

def _en_syl(s: dict) -> str:
    on = {"ph": "p", "th": "t", "kh": "k", "k": "g", "c": "j", "N": "ng", "j": "y",
          "?": "", "khr": "kr", "khl": "kl", "khw": "kw", "phr": "pr", "phl": "pl",
          "kr": "gr", "kl": "gl", "kw": "gw"}.get(s["on"], s["on"])
    v, co = s["v"], s["co"] or ""
    vmap = {"a": "a", "aa": "aa", "i": "i", "ii": "ee", "U": "eu", "UU": "eu",
            "u": "u", "uu": "oo", "e": "e", "ee": "ay", "x": "ae", "xx": "ae",
            "o": "o", "oo": "oh", "O": "aw", "OO": "aw", "@": "er", "@@": "er",
            "ia": "ia", "iia": "ia", "Ua": "eua", "UUa": "eua", "ua": "ua", "uua": "ua"}
    vv = vmap[v]
    if co == "j":
        vv = {"aa": "aai", "a": "ai", "O": "oy", "OO": "oy", "oo": "oy"}.get(v, vv + "i")
        if vv.endswith("ohi"):
            vv = "oy"
        co = ""
    elif co == "w":
        vv = {"a": "ao", "aa": "aao", "i": "iw", "e": "eo", "ee": "eo", "x": "aeo", "xx": "aeo",
              "iia": "io", "ia": "io"}.get(v, vv + "w")
        co = ""
    elif co == "N":
        co = "ng"
    elif co and vv == "ay":  # "ay" before a coda reads badly -> "e"
        vv = "e"
    if vv == "oh" and co:
        vv = "o"
    return on + vv + co


def _id_syl(s: dict) -> str:
    on = {"ph": "p", "th": "t", "kh": "k", "ch": "c", "N": "ng", "j": "y", "?": "",
          "khr": "kr", "khl": "kl", "khw": "kw", "phr": "pr", "phl": "pl"}.get(s["on"], s["on"])
    vmap = {"a": "a", "aa": "a", "i": "i", "ii": "i", "U": "eu", "UU": "eu", "u": "u",
            "uu": "u", "e": "e", "ee": "e", "x": "e", "xx": "e", "o": "o", "oo": "o",
            "O": "o", "OO": "o", "@": "e", "@@": "e", "ia": "ia", "iia": "ia",
            "Ua": "eua", "UUa": "eua", "ua": "ua", "uua": "ua"}
    co = {"N": "ng", "j": "i", "w": "u"}.get(s["co"] or "", s["co"] or "")
    return on + vmap[s["v"]] + co


# Thai tone -> Vietnamese tone. 0 mid, 1 low, 2 falling, 3 high, 4 rising.
_VI_MARK = {"": "", "grave": "̀", "acute": "́", "hook": "̉",
            "tilde": "̃", "dot": "̣"}
_VI_LIVE = {0: "", 1: "dot", 2: "grave", 3: "acute", 4: "hook"}
_VI_DEAD = {0: "dot", 1: "dot", 2: "acute", 3: "acute", 4: "acute"}


def _vi_syl(s: dict) -> str:
    on, v, co, tone = s["on"], s["v"], s["co"] or "", int(s["tone"])
    vowel = {"a": "ă", "aa": "a", "i": "i", "ii": "i", "U": "ư", "UU": "ư", "u": "u",
             "uu": "u", "e": "ê", "ee": "ê", "x": "e", "xx": "e", "o": "ô", "oo": "ô",
             "O": "o", "OO": "o", "@": "â", "@@": "ơ",
             "ia": "iê" if co else "ia", "iia": "iê" if co else "ia",
             "Ua": "ươ" if co else "ưa", "UUa": "ươ" if co else "ưa",
             "ua": "uô" if co else "ua", "uua": "uô" if co else "ua"}[v]
    front = vowel[0] in "iêe"
    onset = {"p": "p", "ph": "p", "t": "t", "th": "th", "k": "k" if front else "c",
             "kh": "kh", "c": "ch", "ch": "ch", "b": "b", "d": "đ",
             "N": "ngh" if front else "ng", "j": "d", "f": "ph", "s": "x",
             "w": "qu" if False else "w", "?": "", "khr": "khr", "khl": "khl",
             "khw": "khw", "kr": "cr", "kl": "cl", "kw": "qu", "phr": "pr",
             "phl": "pl", "pr": "pr", "pl": "pl", "tr": "tr"}.get(on, on)
    if on == "w":  # Vietnamese has no /w/ onset letter; use u/o glide
        onset, vowel = "", ("o" if vowel in ("a", "ă", "e") else "u") + vowel
    if co == "j":
        coda = {"ă": "y", "a": "i"}.get(vowel, "i")
        if vowel == "ă":
            vowel = "a"
        if vowel in ("iê", "ươ", "uô"):
            vowel = {"iê": "iê", "ươ": "ươ", "uô": "uô"}[vowel]
    elif co == "w":
        coda = {"ă": "u", "a": "o", "e": "o"}.get(vowel, "u")
        if vowel == "ă":
            vowel = "a"
    else:
        coda = {"N": "ng", "k": "c"}.get(co, co)
        if not coda and vowel in ("ă", "â"):
            # Vietnamese ă/â need a coda; use the long counterpart
            vowel = {"ă": "a", "â": "ơ"}[vowel]
    dead = co in ("p", "t", "k") or (co == "" and v in ("a", "i", "U", "u", "e", "x", "o", "O", "@"))
    mark = _VI_MARK[(_VI_DEAD if dead else _VI_LIVE)[tone]]
    # put the tone mark on the main vowel (last vowel letter of the nucleus, or the
    # second of ươ/uô/iê which is the vowel with a hat or horn)
    nucleus = vowel
    idx = len(nucleus) - 1
    if len(nucleus) >= 2 and nucleus[0] in "uo" and on == "w":
        idx = len(nucleus) - 1
    elif nucleus in ("ia", "ưa", "ua"):
        idx = 0
    nucleus = nucleus[: idx + 1] + mark + nucleus[idx + 1:]
    import unicodedata
    return unicodedata.normalize("NFC", onset + nucleus + coda)


_SCHEMES = {"en": _en_syl, "id": _id_syl, "vi": _vi_syl}


def thai_to_supertonic(text: str, scheme: str = "en") -> tuple[str, str]:
    """Convert Thai text into (latin_text, supertonic_lang)."""
    if scheme == "royin":
        toks = word_tokenize(normalize_thai(text), keep_whitespace=True)
        latin = " ".join(romanize(t, engine="royin") if re.search(r"[฀-๿]", t)
                         else ("," if t.isspace() else t) for t in toks)
    else:
        f = _SCHEMES[scheme]
        parts = []
        for w in thai_syllables(text):
            if isinstance(w, str):
                parts.append(", " if w == " " else w + " ")
            else:
                parts.append(" ".join(f(s) if isinstance(s, dict) else s for s in w) + " ")
        latin = "".join(parts)
    latin = re.sub(r"\s+([,.!?])", r"\1", latin)
    latin = re.sub(r"(,\s*)+", ", ", latin)
    latin = re.sub(r"\s+", " ", latin).strip(" ,")
    if latin and latin[0].isalpha():
        latin = latin[0].upper() + latin[1:]
    return latin, SCHEME_LANG[scheme]


if __name__ == "__main__":
    import sys
    t = sys.argv[1] if len(sys.argv) > 1 else "สวัสดีครับ วันนี้อากาศดีมาก ไม้ใหม่ไม่ไหม้ ราคา 1,250 บาท"
    for sc in ("royin", "en", "id", "vi"):
        print(sc, "->", thai_to_supertonic(t, sc))
