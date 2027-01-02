"""Corrections in front of FastThaiG2P, checked against how the teacher voices read the same text.

1. read(): numbers, times, units, abbreviations and the repetition mark on the whole text, before it is split at spaces.
2. segment(): re-splits the neighbourhood of a piece the dictionary does not know ("แล้|วจะ" -> "แล้ว|จะ", "อ|ลิ|ซ" -> "อลิซ").
   "|" separates words without a pause; read() puts it around English words.
3. pron(): th_pron.json (word -> units) first, then the dictionary, then the spelling rules.
English words are looked up in th_en.json, which gives them in Thai; other ones go to the English rules of FastThaiG2P.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
UNITS = {"กม.": "กิโลเมตร", "ซม.": "เซนติเมตร", "มม.": "มิลลิเมตร", "กก.": "กิโลกรัม", "มก.": "มิลลิกรัม", "ชม.": "ชั่วโมง", "ตร.กม.": "ตารางกิโลเมตร",
         "ตร.ม.": "ตารางเมตร", "ตร.ว.": "ตารางวา", "ลบ.ม.": "ลูกบาศก์เมตร", "มล.": "มิลลิลิตร"}
ABBR = {"ฯลฯ": "และอื่นๆ", "พ.ศ.": "พุทธศักราช", "ค.ศ.": "คริสต์ศักราช", "กทม.": "กรุงเทพมหานคร", "ดร.": "ดอกเตอร์", "หจก.": "ห้างหุ้นส่วนจำกัด",
        "บจก.": "บริษัทจำกัด", "บมจ.": "บริษัทมหาชนจำกัด", "กม.": "กิโลเมตร", "ชม.": "ชั่วโมง", "จบ.": "จบ", "ฯ": ""}
LETTER = {"ก": "กอ", "ข": "ขอ", "ค": "คอ", "ง": "งอ", "จ": "จอ", "ฉ": "ฉอ", "ช": "ชอ", "ซ": "ซอ", "ด": "ดอ", "ต": "ตอ", "ถ": "ถอ", "ท": "ทอ", "ธ": "ธอ", "น": "นอ",
          "บ": "บอ", "ป": "ปอ", "ผ": "ผอ", "ฝ": "ฝอ", "พ": "พอ", "ฟ": "ฟอ", "ภ": "พอ", "ม": "มอ", "ย": "ยอ", "ร": "รอ", "ล": "ลอ", "ว": "วอ", "ศ": "สอ", "ส": "สอ", "ห": "หอ", "อ": "ออ"}
DIGIT = dict(zip("0123456789", "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า".split()))
_unit = re.compile(r"(?<=[0-9])\s*(" + "|".join(re.escape(k) for k in sorted(UNITS, key=len, reverse=True)) + ")")
_abbr = re.compile("(?<![ก-๛])(" + "|".join(re.escape(k) for k in sorted(ABBR, key=len, reverse=True) if k != "ฯ") + ")|ฯ")
CONS = re.compile("[ก-ฮ]")


def _time(m):
    h, mi = int(m[1]), int(m[2])
    return f" {h} นาฬิกา " + (f"{mi} นาที " if mi else "") if h <= 24 and mi < 60 else m[0]


_AFTER = ("บาท|คน|องศา|ถนน|ซอย|หมู่|ตรงกับ|ออกเวลา|จำนวน|เป็น|ปี|วัน|เดือน|สัปดาห์|ชั่วโมง|นาที|วินาที|โมง|ทุ่ม|นาฬิกา|ครั้ง|ชิ้น|อัน|ตัว|เล่ม|แห่ง|ใบ|คัน|หลัง|ห้อง|ชั้น|เครื่อง|"
          "กล่อง|ขวด|แก้ว|จาน|ชุด|คู่|ข้อ|หน้า|บท|เท่า|ขวบ|รอบ|ราย|กิโล|เมตร|เซนติเมตร|มิลลิ|ตาราง|ไร่|ลิตร|กรัม|ตัน|เปอร์เซ็นต์|ดอลลาร์|ยูโร|เยน|สตางค์|ร้อย|พัน|หมื่น|แสน|ล้าน|"
          "มกรา|กุมภา|มีนา|เมษา|พฤษภา|มิถุนา|กรกฎา|สิงหา|กันยา|ตุลา|พฤศจิกา|ธันวา")


_f = os.path.join(HERE, "th_en.json")
E = json.load(open(_f, encoding="utf-8")) if os.path.exists(_f) else dict(EN={}, LETTERS={}, UNITS={}, PRON={})
_TLD = {"th", "co", "go", "ac", "or", "io", "ai", "org", "gov", "edu", "tv", "me", "in"}
_url = re.compile(r"(?:https?://)?(?<![A-Za-z0-9@.])((?:[A-Za-z0-9_-]+\.)*[A-Za-z0-9_-]+@)?((?:[A-Za-z0-9-]+\.)+(?:com|net|org|co|th|io|ai|app|dev|me|tv|info|edu|gov))(?![A-Za-z0-9])((?:/[A-Za-z0-9_.-]+)*)/?")
_en_unit = re.compile(r"(?<=[0-9])\s?(" + "|".join(sorted(map(re.escape, E["UNITS"]), key=lambda k: (-len(k), k)) or ["(?!)"]) + ")(?![A-Za-z0-9])")
_en = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def spell(w):
    return "|".join(E["LETTERS"][c] for c in w.upper())


def _word(w, url=False):
    """One English word: from the list, letter by letter, or unchanged for the English rules."""
    k = w.lower()
    short = w.isupper() and len(w) < 4 and w not in ("OK", "PRO", "MAX", "NEW", "AIR")
    if len(w) == 1 or url and k in _TLD:
        return spell(w)
    if not short:
        for c in (k, re.sub("'s$", "", k), re.sub("s$", "", k) if len(k) > 4 else k):
            if c in E["EN"]:
                return E["EN"][c]
    w = w.split("'")[0]
    parts = re.findall("[A-Z]+(?![a-z])|[A-Z]?[a-z]+", w)
    if len(parts) > 1:  # ChatBot, HbA
        return "|".join(_word(p) for p in parts)
    return spell(w) if short or not re.search("[aeiouyAEIOUY]", w) else w


def _digits(m):
    d = m[0]
    return "|".join(DIGIT[c] for c in d) if len(d) > 2 or d[0] == "0" else d


def _address(m):
    def part(s):
        s = re.sub("[0-9]+", lambda x: "|" + "|".join(DIGIT[c] for c in x[0]) + "|", s)
        return re.sub("[A-Za-z]+", lambda x: "|" + _word(x[0], True) + "|", s).replace("-", "|ขีด|").replace("_", "|ขีดล่าง|").replace(".", "|ดอต|")
    user, host, path = m[1] or "", m[2], m[3]
    return (part(user[:-1]) + "|แอต|" if user else "") + part(host) + "".join("|ทับ|" + part(p) for p in path.split("/")[1:])


def english(text):
    """English words, letters and units -> Thai, set off by "|". The spaces around them are spelling, not pauses."""
    text = text.replace("’", "'").replace("C++", "C plus plus").replace("C#", "C sharp")
    text = _url.sub(lambda m: "|" + _address(m) + "|", text)
    text = re.sub(r"(?<![A-Za-z])(Mr|Mrs|Ms|Dr|vs|etc)\.", lambda m: "|" + E["EN"].get(m[0].lower(), m[1]) + "|", text)
    text = re.sub(r"(?<![A-Za-z])Co\.,? ?Ltd\.?", "|จำกัด|", text)
    text = _en_unit.sub(lambda m: E["UNITS"][m[1]] + "|", text)
    text = re.sub("(?<=[A-Za-z])-(?=[A-Za-z])|(?<=[A-Za-z]) ?- ?(?=[0-9])", lambda m, t=text: "" if m[0] == "-" and _joined(t, m) else "|", text)
    text = re.sub("(?<=[A-Za-z])\\s?&\\s?(?=[A-Za-z])", " and ", text)
    text = re.sub("(?<=[A-Za-z])[0-9]+(?![0-9.,:])", lambda m: "|" + _digits(m), text)
    text = _en.sub(lambda m: "|" + _word(m[0]) + "|", text)
    return re.sub(r"(?<!ครับ)(?<!ค่ะ)(?<!คะ)(?<!นะ)[ |]*\|[ |]*", "|", text)


def _joined(text, m):
    """Is the hyphen inside a word of the list (Wi-Fi, e-mail)?"""
    a, b = re.search("[A-Za-z]+$", text[:m.start()]), re.match("[A-Za-z]+", text[m.end():])
    return bool(a and b) and (a[0] + b[0]).lower() in E["EN"]


def read(text):
    from pythaitts.pretrained.fastthaig2p.normalizer import normalize
    text = english(text)
    text = re.sub("[๐-๙]", lambda m: str(ord(m[0]) - 0x0E50), text)
    text = re.sub(r"\s+ๆ", "ๆ", text)
    text = re.sub(r"(คน|ตัว|สิ่ง|ของ|เรื่อง|อย่าง|ที่|วัน|แห่ง)(อื่น|ดี|ใหม่|เก่า|เล็ก|ใหญ่|แรก|ต่าง|สวย|ง่าย|เดิม)ๆ", r"\1\2 \2 ", text)  # คนอื่นๆ: only อื่น repeats
    text = re.sub(r"(?<![0-9.])([0-9]{1,2})[:.]([0-9]{2})\s*น\.", _time, text)
    text = re.sub(r"(?<![0-9.,:])([0-9]{1,2})\s*น\.", r"\1 นาฬิกา ", text)
    text = re.sub(r"(?<![0-9:])([0-9]{1,2}):([0-9]{2})(?![0-9:])", _time, text)
    text = re.sub(r"(?<![0-9])0[0-9]{1,2}[- ]?[0-9]{3}[- ]?[0-9]{3,4}(?![0-9])", lambda m: " " + " ".join(DIGIT[c] for c in m[0] if c in DIGIT) + " ", text)
    text = re.sub(r"(?<=[0-9])\s*[-–]\s*(?=[0-9])", "ถึง", text)
    text = _unit.sub(lambda m: UNITS[m[1]], text)
    text = _abbr.sub(lambda m: ABBR[m[0]], text)
    # a number is spoken as part of the phrase around it, up to its unit; otherwise the pause after it stays
    text = re.sub(r" ?([0-9][0-9,]*(?:\.[0-9]+)?)(?: (?=" + _AFTER + "))?", r"\1", text)
    text = re.sub(r"(?<![ก-๛])((?:[ก-ฮ]\.)+)", lambda m: "".join(LETTER.get(c, c) + " " for c in m[1] if c != "."), text)  # ม.5 -> มอ 5
    text = text.replace("%", "เปอร์เซ็นต์").replace("฿", "บาท")
    return re.sub(r"\s+", " ", re.sub("[^ก-ฺเ-๎A-Za-z0-9\\s,.!?'|]|(?<![A-Za-z])'|'(?![A-Za-z])", " ", normalize(text))).strip()


class Fix:
    def __init__(self, g, pron=None, en=None):
        self.g, self.D, self.V = g, g._ipa, g._tokenizer.vocab
        f = os.path.join(HERE, "th_pron.json")
        self.P = pron if pron is not None else json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}
        self.E = E["PRON"] if en is None else en
        # entries that only split other words apart, or that spell an ordinary word letter by letter
        self.skip = {"วจะ"}

    def known(self, w):
        return w in self.P or (w in self.D and w not in self.skip)

    def _dp(self, s):
        """Fewest unknown characters, then fewest words."""
        from pythainlp.tokenize.tcc import tcc_pos
        n, cuts = len(s), tcc_pos(s)
        best = [(0, 0, [])] + [None] * n
        for i in range(n):
            if best[i] is None:
                continue
            u, k, seg = best[i]
            for j in range(i + 1, min(n, i + 30) + 1):
                if j not in cuts:
                    continue
                w = s[i:j]
                ok = len(w) > 1 and self.known(w)
                if not ok and j - i > 6:
                    continue
                c = (u + (0 if ok else 3 + len(w)), k + 1, seg + [w])
                if best[j] is None or c[:2] < best[j][:2]:
                    best[j] = c
        return best[n][2] if best[n] else [s]

    def segment(self, part):
        if "|" in part:
            return [w for p in part.split("|") if p for w in (["|" + p] if p in self.E else [p] if self.known(p) else self.segment(p))]  # "|": read as the English word
        T = [t for t in self.g._tokenizer.tokenize(part) if t.strip()]
        bad = [j for j, t in enumerate(T) if re.search("[ก-ฮ]", t) and not self.known(t)]
        if not bad:
            return T
        out, j = [], 0
        while j < len(T):
            if j not in bad:
                out.append(T[j])
                j += 1
                continue
            e = j + 1
            while e < len(T) and (e in bad or len(T[e]) <= 2 and e + 1 in bad):
                e += 1
            pre = out.pop() if out and len(out[-1]) <= 4 and CONS.search(out[-1]) else ""
            post = T[e] if e < len(T) and len(T[e]) <= 4 and CONS.search(T[e]) else ""
            old = [t for t in [pre, *T[j:e], post] if t]
            new = self._dp("".join(old)) if any(len(t) <= 3 for t in T[j:e]) else old
            lost = lambda W: sum(len(w) for w in W if not self.known(w))  # noqa: E731
            out += self._join(new if lost(new) < lost(old) else old)
            j = e + bool(post)
        return out

    def _join(self, W):
        """A lone consonant is the end of the open syllable before it, else the start of the next piece."""
        W = list(W)
        k = 0
        while k < len(W):
            w = W[k]
            if len(W) > 1 and re.fullmatch("[ก-ฮ]([ก-ฮ]?์)?", w) and w != "ณ":
                p, n = W[k - 1] if k else "", W[k + 1] if k + 1 < len(W) else ""
                opened = re.search("[าิีึืุูแเโ็่-๋]$", p) or re.fullmatch("[เแโ][ก-ฮ]{1,2}[็่-๋]?", p)
                opened = opened and not re.search("[ไใ]", p) and not (w == "อ" and not re.search("เ[ก-ฮ]{1,2}[่-๋]?$|ื[่-๋]?$", p))
                if opened and not (self.known(p) and len(p) > 2 and n and not self.known(n)):
                    W[k - 1: k + 1] = [p + w]
                    continue
                if p and w in "ฎฏ":  # ปรากฎ, กฏ
                    W[k - 1: k + 1] = [p + w]
                    continue
                if n:
                    W[k: k + 2] = [w + n]
                    continue
                if p:
                    W[k - 1: k + 1] = [p + w]
                    k -= 1
                    continue
            k += 1
        return W

    def pron(self, w):
        """IPA of one word (units of th_pron.json joined by spaces are turned into one string)."""
        from pythaitts.pretrained.fastthaig2p.fallback import fallback_g2p
        if w[:1] == "|":
            return self.E[w[1:]]
        if w in self.P:
            return self.P[w]
        d = self.D.get(w)
        if d and w not in self.skip:
            return d
        if re.fullmatch("[A-Za-z']+", w):
            from pythaitts.pretrained.fastthaig2p.en_g2p import en_g2p
            return en_g2p(w)
        return fallback_g2p(w)
