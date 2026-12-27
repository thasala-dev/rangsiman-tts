"""Accepted teacher clips -> flat training cache (wav int16, F0, token ids).

    nice -n 10 python kokoro_th/prep.py --out kokoro_th/data --workers 12 [--limit 600]
"""
import argparse
import json
import os
import random
import re
import sys
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SR, HOP = 24000, 600
VOICES = ["kanya", "mint", "kawin", "korn"]


def key(s):
    return re.sub(r"[\s.,!?ๆ\"'“”\-]", "", s)


def work(r):
    os.environ["OMP_NUM_THREADS"] = "1"
    import pyworld
    import soundfile as sf
    from scipy.signal import resample_poly
    from th_text import tokenize
    try:
        ids = tokenize(r["text"])
        w, sr = sf.read(r["path"], dtype="float32")
        if w.ndim == 2:
            w = w.mean(1)
        if sr != SR:
            w = resample_poly(w, SR, sr).astype(np.float32)
        # trim the edges to at most 0.15 s of silence
        n = len(w) // 240
        e = np.sqrt((w[:n * 240].reshape(n, 240) ** 2).mean(1) + 1e-12)
        on = np.where(e > 0.02 * np.percentile(e, 95) + 1e-4)[0]
        w = w[max(0, on[0] * 240 - 3600): min(len(w), (on[-1] + 1) * 240 + 3600)]
        w = w * min(0.07 / np.sqrt((w ** 2).mean()), 0.95 / np.abs(w).max())
        T = len(w) // HOP
        w = w[: T * HOP]
        if not (8 <= len(ids) <= 500) or T < 1.15 * (len(ids) + 2):
            return r | {"bad": f"tokens {len(ids)} frames {T}"}
        f0, _ = pyworld.harvest(w.astype(np.float64), SR, f0_floor=65, f0_ceil=500, frame_period=12.5)
        f0 = np.pad(f0, (0, max(0, 2 * T - len(f0))))[: 2 * T].astype(np.float32)
        return r | {"ids": ids, "T": T, "w": (w * 32767).astype(np.int16), "f0": f0}
    except Exception as ex:  # noqa: BLE001
        return r | {"bad": repr(ex)[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/work/data")
    ap.add_argument("--test", default="/work/rts/thai_test/sentences_80.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cer", type=float, default=0.05)
    ap.add_argument("--val-per-voice", type=int, default=25)
    a = ap.parse_args()
    test = {key(l) for l in open(a.test, encoding="utf-8") if l.strip()}
    sents = {r["id"]: [key(s) for s in r["sentences"]] for r in map(json.loads, open(a.root + "/text/corpus_long.jsonl", encoding="utf-8"))}
    rows, drop = [], 0
    for d in ("distill", "distill_long"):
        for l in open(f"{a.root}/{d}/train.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["lang"] != "th" or r["speaker"] not in VOICES or r["cer"] > a.cer or re.search("[A-Za-z]", r["text"]):
                continue
            sid = os.path.basename(r["wav"]).split("__")[0]
            ss = sents.get(sid) or [key(r["text"])]
            if test & set(ss):
                drop += 1
                continue
            rows.append(dict(text=r["text"], path=f"{a.root}/{d}/{r['wav']}", spk=VOICES.index(r["speaker"]), ss=ss, cer=r["cer"]))
    rng = random.Random(3)
    rng.shuffle(rows)
    val, seen = [], [0] * 4
    for r in rows:
        if seen[r["spk"]] < a.val_per_voice:
            seen[r["spk"]] += 1
            val.append(r)
    vs = {s for r in val for s in r["ss"]}
    ids = {id(r) for r in val}
    train = [r for r in rows if id(r) not in ids and not vs & set(r["ss"])]
    print(f"evaluation sentences dropped {drop}; train {len(train)} val {len(val)} (removed {len(rows) - len(val) - len(train)} sharing a val sentence)", flush=True)
    if a.limit:
        train = train[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    pos = 0
    bad = []
    man = []
    with open(a.out + "/wav.i16", "wb") as fw, open(a.out + "/f0.f32", "wb") as ff, Pool(a.workers) as pool:
        todo = [r | {"split": "val"} for r in val] + [r | {"split": "train"} for r in train]
        for n, r in enumerate(pool.imap(work, todo, chunksize=8)):
            if "bad" in r:
                bad.append(r["bad"])
                continue
            fw.write(r.pop("w").tobytes())
            ff.write(r.pop("f0").tobytes())
            r["pos"] = pos  # in 600-sample frames
            pos += r["T"]
            r.pop("ss")
            man.append(r)
            if n % 1000 == 0:
                print(n, round(pos * HOP / SR / 3600, 2), "h", flush=True)
    with open(a.out + "/manifest.jsonl", "w", encoding="utf-8") as f:
        for r in man:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("clips", len(man), "hours", round(pos * HOP / SR / 3600, 2), "bad", len(bad), bad[:5])


if __name__ == "__main__":
    main()
