"""Corrections in front of FastThaiG2P, checked against how the teacher voices read the same text.

1. read(): numbers, times, units, abbreviations and the repetition mark on the whole text, before it is split at spaces.
2. segment(): re-splits the neighbourhood of a piece the dictionary does not know ("แล้|วจะ" -> "แล้ว|จะ", "อ|ลิ|ซ" -> "อลิซ").
3. pron(): th_pron.json (word -> units) first, then the dictionary, then the spelling rules.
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


def read(text):
    from pythaitts.pretrained.fastthaig2p.normalizer import normalize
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
    return re.sub(r"\s+", " ", re.sub("[^ก-ฺเ-๎A-Za-z0-9\\s,.!?']|(?<![A-Za-z])'|'(?![A-Za-z])", " ", normalize(text))).strip()


class Fix:
    def __init__(self, g, pron=None):
        self.g, self.D, self.V = g, g._ipa, g._tokenizer.vocab
        f = os.path.join(HERE, "th_pron.json")
        self.P = pron if pron is not None else json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}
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
        if w in self.P:
            return self.P[w]
        d = self.D.get(w)
        if d and w not in self.skip:
            return d
        if re.fullmatch("[A-Za-z']+", w):
            from pythaitts.pretrained.fastthaig2p.en_g2p import en_g2p
            return en_g2p(w)
        return fallback_g2p(w)
