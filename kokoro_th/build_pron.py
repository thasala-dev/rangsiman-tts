"""th_pron.json: corrected pronunciations (word -> IPA), used before the FastThaiG2P dictionary.

Sources, first match wins: HAND; the spelling rules where the teacher audio prefers them (choose_pron.py); entries broken in
a recognisable way (split diphthongs, อย่/อยู่ read with an extra syllable, เหตุ with a stray final syllable, ordinary words
spelled letter by letter); and tones where the spelling rules and the word's own parts agree against the entry.
    python kokoro_th/build_pron.py kokoro_th/audit kokoro_th/th_pron.json
"""
import json
import os
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import th_text as X  # noqa: E402
from audit_labels import TONES, split  # noqa: E402
from choose_pron import rule, units  # noqa: E402

LOW, FALL, HIGH, RISE = "˨˩", "˥˩", "˦˥", "˩˩˦"
SPELLED = "กบ จบ พล นม บก ชม สก ตง ชร รร".split()
HAND = {"ราชดำเนิน": "raː˥˩t̚t͡ɕʰa˦˥da˧mnɤː˧n", "ดอลลาร์": "dɔ˧nlaː˥˩", "ชั่วโมง": "t͡ɕʰua̯˥˩moː˧ŋ", "เช้า": "t͡ɕʰaː˦˥w", "กิโลเมตร": "ki˨˩lo˧meː˦˥t̚",
        "อลิซ": "ʔa˨˩li˦˥s", "อลิส": "ʔa˨˩li˦˥s", "จีฟ": "t͡ɕiː˧p̚", "จีฟส์": "t͡ɕiː˧s", "แฮช": "hɛː˥˩t̚",
        "ไทย": "tʰa˧j", "แอปพลิเคชัน": "ʔɛ˦˥p̚pʰli˦˥kʰeː˧t͡ɕʰa˥˩n", "แอปเปิ้ล": "ʔɛ˦˥p̚pɤ˥˩n", "โปรแกรมคอมพิวเตอร์": "proː˧krɛː˧mkʰɔ˧mpʰi˧wtɤː˥˩"}
# said with a high tone in ordinary speech, and so by the teacher (pitch audit); not hills (ภูเขา) or silk (ผ้าไหม)
SPEECH = "เขา ฉัน ไหม พวกเขา ตามใจเขา ดิฉัน ดีฉัน หม่อมฉัน อีฉัน อิฉัน ใช่ไหม เดินไหม".split()


def joined(us):
    return "".join(us)


def mend(w, us):
    """Repairs that need no other evidence."""
    out = []
    for u in us:
        b, t = split(u)
        if out and t is not None and b in ("a", "aː"):
            pb, pt = split(out[-1])
            if pt is not None and pb.rstrip("ː") in ("u", "i", "ɯ"):  # tu˧.a˧ -> tua̯˧
                out[-1] = pb.rstrip("ː") + "a̯" + TONES[t]
                continue
        out.append(u)
    if re.search("อย่า|อยู่|อยาก", w):
        k = 0
        while k + 2 < len(out):  # ʔa˨˩.juː -> juː˨˩
            if out[k] == "ʔ" and out[k + 1] == "a" + LOW and out[k + 2] == "j" and k + 3 < len(out) and split(out[k + 3])[0] in ("aː", "uː"):
                out[k: k + 4] = ["j", split(out[k + 3])[0] + LOW]
            k += 1
    if w.endswith("เหตุ") and out[-3:] == ["t", "u" + LOW, "ʔ"] and out[-4] == "t̚":
        out = out[:-3]
    return out


def parts(w):
    F, D = X.fix(), X.g2p()._ipa
    r, d = rule(w), units(D[w])
    if not d:
        return None
    m = mend(w, d)
    if r and r != m and len(r) == len(m):
        s = [(split(a), split(b)) for a, b in zip(m, r) if a != b]
        same = all(a[1] is not None and b[1] is not None and a[0].replace("ː", "") == b[0].replace("ː", "") for a, b in s)
        if same and any(a[1] != b[1] for a, b in s):
            n, best = len(w), [(0, [])] + [None] * len(w)
            for i in range(n):
                if best[i] is not None:
                    for j in range(i + 2, n + 1):
                        x = w[i:j]
                        if x != w and x in D and x not in F.skip and (best[j] is None or best[i][0] + 1 < best[j][0]):
                            best[j] = (best[i][0] + 1, best[i][1] + [x])
            if best[n] and [u for x in best[n][1] for u in mend(x, units(D[x]))] == r:
                return w, r, "parts"
    return (w, m, "mend") if m != d else None


def main():
    a, out = sys.argv[1:3]
    D = X.g2p()._ipa
    X.fix().P = {}
    P, src = {}, {}
    ch = {r["w"]: r for r in json.load(open(a + "/choose.json"))}
    with Pool(6) as p:
        for x in p.imap_unordered(parts, [w for w in D if re.fullmatch("[ก-๎]{2,}", w)], chunksize=300):
            if x:
                c = ch.get(x[0])
                if x[2] == "parts" and c and c["n"] >= 8 and c["rule"] and c["rule"]["gain"] < -1:
                    continue  # the audio clearly keeps the entry
                P[x[0]], src[x[0]] = joined(x[1]), x[2]
    for w, c in ch.items():
        r = c["rule"]
        if r and w in D and r["won"] >= .6 and (r["gain"] > 0 if c["n"] >= 3 else r["gain"] >= 8):
            P[w], src[w] = joined(c["rule"]["pron"].split()), "audio"
    for w in SPELLED:
        P[w], src[w] = joined(rule(w)), "spelled"
    for w in SPEECH:
        u = units(P.get(w, D.get(w, "")))
        if u:
            tail = {"า": ["kʰ", "a" + RISE, "w"], "น": ["t͡ɕʰ", "a" + RISE, "n"], "ม": ["m", "a" + RISE, "j"]}[w[-1]]
            if u[-3:] == tail:
                u[-2] = "a" + HIGH
                P[w], src[w] = joined(u), "speech"
    for w, x in HAND.items():
        P[w], src[w] = x, "hand"
    for w, x in P.items():
        assert units(x) and (src[w] == "hand" or joined(units(x)) == x), (w, x, units(x))
    json.dump(dict(sorted(P.items())), open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    import collections
    import random
    print(len(P), collections.Counter(src.values()))
    random.seed(2)
    for s in ("mend", "speech", "spelled"):
        ws = [w for w in P if src[w] == s]
        print("==", s, " ; ".join(f"{w} {joined(units(D.get(w, '')))} > {P[w]}" for w in random.sample(ws, min(45, len(ws)))))


if __name__ == "__main__":
    main()
