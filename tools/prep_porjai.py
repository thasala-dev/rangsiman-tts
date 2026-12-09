"""Preprocess Porjai-Thai-voice-dataset-central (CC BY-SA 4.0) shards for Rangsiman TTS.

Porjai text is word-segmented with spaces ("วันนี้ อากาศ ดี"); we remove spaces between Thai
characters so the input matches normal written Thai. Audio is 16 kHz MP3 and is resampled to
44.1 kHz before the speech encoder, so its latents are band-limited (<8 kHz). Training therefore
tags these rows with source="porjai" and gives them their own learnable style.

    python tools/prep_porjai.py --parquet data/raw/porjai/train-00000-of-00016.parquet \
        --encoder speech-encoder.pt --osttts-src <open-supertonic-tts>/src --out data/porjai

Writes data/porjai/latents/<utt>.npy (float16 144xT) and appends to train.jsonl / val.jsonl.
"""

import argparse
import io
import json
import os
import random
import re
import sys
import unicodedata
import warnings

warnings.filterwarnings("ignore")

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_encoder_check import SR, encode, load_encoder  # noqa: E402
from thai_frontend import normalize_thai  # noqa: E402

THAI = "฀-๿"


def unsegment(s):
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(rf"(?<=[{THAI}]) (?=[{THAI}])", "", s)


def load_audio(b):
    x, sr = librosa.load(io.BytesIO(b), sr=None, mono=True)
    return x, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="+", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--osttts-src", required=True)
    ap.add_argument("--out", default="data/porjai")
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--max-sec", type=float, default=16.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    enc, pre = load_encoder(a.encoder, a.osttts_src)
    idx = json.load(open(os.path.expanduser("~/.cache/supertonic3/onnx/unicode_indexer.json")))
    os.makedirs(f"{a.out}/latents", exist_ok=True)
    done = {os.path.basename(p)[:-4] for p in os.listdir(f"{a.out}/latents")}

    rows, dropped, k = [], {"text": 0, "len": 0, "chars": 0, "rate": 0}, 0
    for path in a.parquet:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64, columns=["audio", "sentence", "utterance"]):
            for audio, sent, utt in zip(*[batch.column(c).to_pylist() for c in ("audio", "sentence", "utterance")]):
                k += 1
                if a.limit and k > a.limit:
                    break
                text = normalize_thai(unsegment(sent or ""))
                if not text or re.search(r"[A-Za-z0-9]", text):
                    dropped["text"] += 1
                    continue
                nfkd = unicodedata.normalize("NFKD", text)
                if any(ord(c) > 0xFFFF or idx[ord(c)] == -1 for c in nfkd):
                    dropped["chars"] += 1
                    continue
                uid = utt.replace("/", "_")
                if uid in done:
                    continue
                x, sr = load_audio(audio["bytes"])
                x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=SR)
                x, _ = librosa.effects.trim(x, top_db=35)
                pad = int(0.05 * SR)
                x = np.pad(x, (pad, pad)).astype(np.float32)
                dur = len(x) / SR
                if not 0.8 <= dur <= a.max_sec:
                    dropped["len"] += 1
                    continue
                n_ch = len(re.sub(r"[\sัิ-ฺ็-๎]", "", text))
                if not 3.0 <= n_ch / dur <= 25.0:  # implausible speaking rate -> bad alignment/trim
                    dropped["rate"] += 1
                    continue
                lat = encode(x, enc, pre)
                np.save(f"{a.out}/latents/{uid}.npy", lat.astype(np.float16))
                rows.append(dict(id=uid, text=text, phones="", dur=round(dur, 4), n_lat=int(lat.shape[1]),
                                 source="porjai"))
                if len(rows) % 500 == 0:
                    h = sum(r["dur"] for r in rows) / 3600
                    print(f"seen={k} kept={len(rows)} hours={h:.2f} dropped={dropped}", flush=True)
            if a.limit and k > a.limit:
                break

    random.Random(0).shuffle(rows)
    val, train = rows[: a.n_val], rows[a.n_val:]
    for name, part in (("train", train), ("val", val)):
        with open(f"{a.out}/{name}.jsonl", "a", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"done: train={len(train)} val={len(val)} hours={sum(r['dur'] for r in rows) / 3600:.2f} dropped={dropped}")


if __name__ == "__main__":
    main()
