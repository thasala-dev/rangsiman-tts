"""Preprocess TSync2 for Rangsiman TTS training.

For each clip: trim silence -> RMS-normalize -> speech encoder -> 144-ch latent
(the exact space Supertonic-3's generator produces and its vocoder consumes).

    python tools/prep_tsync2.py --zip data/raw/AIFORTHAI-TSync2Corpus.zip \
        --encoder speech-encoder.pt --osttts-src <open-supertonic-tts>/src --out data/tsync2

Writes:
    data/tsync2/latents/<id>.npy   float16 (144, T_lat)
    data/tsync2/train.jsonl, val.jsonl   {"id","text","phones","dur","n_lat"}
"""

import argparse
import io
import json
import os
import random
import sys
import unicodedata
import warnings
import zipfile

warnings.filterwarnings("ignore")

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from phase1_encoder_check import SR, encode, load_encoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--osttts-src", required=True)
    ap.add_argument("--out", default="data/tsync2")
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--max-sec", type=float, default=16.0)
    a = ap.parse_args()

    enc, pre = load_encoder(a.encoder, a.osttts_src)
    idx = json.load(open(os.path.expanduser("~/.cache/supertonic3/onnx/unicode_indexer.json")))
    os.makedirs(f"{a.out}/latents", exist_ok=True)

    z = zipfile.ZipFile(a.zip)
    wavs = sorted(n for n in z.namelist() if n.endswith(".wav"))
    rows, dropped = [], {"text": 0, "len": 0, "chars": 0}
    for k, w in enumerate(wavs):
        base = os.path.basename(w)[:-4]
        tname = f"TSync2/wrd_ph/{base}.txt"
        if tname not in z.namelist():
            dropped["text"] += 1
            continue
        lines = z.read(tname).decode("utf-8").splitlines()
        text = lines[0].replace("|", "").strip()
        phones = lines[2].strip() if len(lines) > 2 else ""
        if not text or any(c.isdigit() for c in text):
            dropped["text"] += 1
            continue
        nfkd = unicodedata.normalize("NFKD", text)
        if any(ord(c) > 0xFFFF or idx[ord(c)] == -1 for c in nfkd):
            dropped["chars"] += 1
            continue
        x, sr = sf.read(io.BytesIO(z.read(w)))
        if x.ndim > 1:
            x = x.mean(1)
        if sr != SR:
            x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=SR)
        x, _ = librosa.effects.trim(x, top_db=40)
        pad = int(0.05 * SR)
        x = np.pad(x, (pad, pad)).astype(np.float32)
        dur = len(x) / SR
        if not 0.8 <= dur <= a.max_sec:
            dropped["len"] += 1
            continue
        lat = encode(x, enc, pre)  # (144, T_lat)
        np.save(f"{a.out}/latents/{base}.npy", lat.astype(np.float16))
        rows.append(dict(id=base, text=text, phones=phones, dur=round(dur, 4), n_lat=int(lat.shape[1])))
        if k % 200 == 0:
            print(f"{k}/{len(wavs)} kept={len(rows)} dropped={dropped}", flush=True)

    random.Random(0).shuffle(rows)
    val, train = rows[: a.n_val], rows[a.n_val:]
    for name, part in (("train", train), ("val", val)):
        with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hours = sum(r["dur"] for r in rows) / 3600
    print(f"done: train={len(train)} val={len(val)} hours={hours:.2f} dropped={dropped}")


if __name__ == "__main__":
    main()
