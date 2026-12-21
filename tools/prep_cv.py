"""Common Voice Thai (CC0) -> Rangsiman TTS phoneme training data (v1.1).

Selection (metadata only, no audio decoded):
  * validated clips with down_votes == 0
  * text normalizes to Thai only (no Latin letters or digits left) and G2P gives clean IPA
  * at most --cap clips per speaker (Common Voice is dominated by a few speakers);
    teen speakers keep up to --teen-cap clips (used later for the averaged teen voices)
  * a random sample of --target clips from the non-teen pool
Audio: decoded, resampled to 44.1 kHz, trimmed (top_db 35), 0.8-12 s, speaking rate 3-25 chars/s,
then encoded to 144-channel latents. Speakers are stored as a short hash only.

    python tools/prep_cv.py --encoder <speech-encoder.pt> --osttts-src <open-supertonic-tts/src> \
        --out data/cv_ph --shard 0 --nshards 2
    python tools/prep_cv.py --merge --out data/cv_ph --nshards 2
"""

import argparse
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rangsiman_g2p as R  # noqa: E402
from thai_frontend import normalize_thai  # noqa: E402

_KEY = re.compile(r"[\s.,!?ๆ\"'“”\-]")


def test_sentences():
    """Evaluation sentences, which must never be trained on (several of the 80 come from Common Voice)."""
    out = set()
    for f in glob.glob(os.path.join(ROOT, "thai_test/sentences*.txt")):
        out |= {_KEY.sub("", normalize_thai(ln)) for ln in open(f, encoding="utf-8") if ln.strip()}
    return out


BAD_IPA = re.compile(r"[฀-๿0-9]")
SR = 44100


def select(files, a):
    rng = random.Random(0)
    meta = []
    for fi, f in enumerate(files):
        t = pq.read_table(f, columns=["client_id", "sentence", "down_votes", "age", "gender"]).to_pylist()
        for ri, r in enumerate(t):
            if r["down_votes"]:
                continue
            meta.append((fi, ri, r))
    by_spk = {}
    for m in meta:
        by_spk.setdefault(m[2]["client_id"], []).append(m)
    teens, pool = [], []
    for spk, ms in by_spk.items():
        rng.shuffle(ms)
        if ms[0][2]["age"] == "teens":
            teens += ms[: a.teen_cap]
        else:
            pool += ms[: a.cap]
    rng.shuffle(pool)
    chosen = teens + pool[: a.target]
    print(f"pool after cap={len(pool)} teens={len(teens)} chosen={len(chosen)}", flush=True)
    return sorted(chosen, key=lambda m: (m[0], m[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/cv_th/raw/th/validated")
    ap.add_argument("--encoder")
    ap.add_argument("--osttts-src")
    ap.add_argument("--out", default="data/cv_ph")
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--teen-cap", type=int, default=150)
    ap.add_argument("--target", type=int, default=25000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--device", default="cpu", help="encoder device (cuda for the DGX)")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/latents", exist_ok=True)

    if a.merge:
        rows = []
        for i in range(a.nshards):
            rows += [json.loads(l) for l in open(f"{a.out}/rows_{i}.jsonl", encoding="utf-8")]
        held = test_sentences()
        n_all = len(rows)
        rows = [r for r in rows if _KEY.sub("", r["thai"]) not in held]
        print(f"removed {n_all - len(rows)} clips whose sentence is in thai_test/")
        rng = random.Random(0)
        rng.shuffle(rows)
        non_teen = [r for r in rows if r["age"] != "teens"]
        val_ids = {r["id"] for r in non_teen[: a.n_val]}
        for name, part in (("train", [r for r in rows if r["id"] not in val_ids]),
                           ("val", [r for r in rows if r["id"] in val_ids])):
            with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f:
                for r in part:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        teen = [r for r in rows if r["age"] == "teens"]
        print(f"merged: rows={len(rows)} hours={sum(r['dur'] for r in rows) / 3600:.2f} "
              f"teens={len(teen)} ({sum(r['dur'] for r in teen) / 3600:.2f} h) val={len(val_ids)}")
        return

    from phase1_encoder_check import encode, load_encoder
    files = sorted(glob.glob(f"{a.raw}/*/*.parquet"))
    chosen = select(files, a)
    mine = [m for k, m in enumerate(chosen) if k % a.nshards == a.shard]
    enc, pre = load_encoder(a.encoder, a.osttts_src)
    if a.device != "cpu":
        enc_d = enc.to(a.device)
        enc = lambda m: enc_d(m.to(a.device)).cpu()  # noqa: E731
    codes = R.carriers()
    out_rows = open(f"{a.out}/rows_{a.shard}.jsonl", "a", encoding="utf-8")
    done = {os.path.basename(p)[:-4] for p in os.listdir(f"{a.out}/latents")}
    dropped = dict(text=0, g2p=0, len=0, rate=0, audio=0)
    kept, cur_file, table = 0, None, None
    for n, (fi, ri, r) in enumerate(mine, 1):
        uid = "cv_" + hashlib.sha1(f"{fi}_{ri}_{r['sentence']}".encode()).hexdigest()[:12]
        if uid in done:
            continue
        text = normalize_thai(re.sub(r"\s+", " ", r["sentence"] or "").strip())
        if not text or re.search(r"[A-Za-z0-9]", text):
            dropped["text"] += 1
            continue
        ipa = R.g2p().convert(text)
        if BAD_IPA.search(ipa):
            dropped["g2p"] += 1
            continue
        if cur_file != fi:
            table = pq.read_table(files[fi], columns=["audio"]).column("audio")
            cur_file = fi
        try:
            x, sr = librosa.load(io.BytesIO(table[ri].as_py()["bytes"]), sr=None, mono=True)
        except Exception:
            dropped["audio"] += 1
            continue
        x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=SR)
        x, _ = librosa.effects.trim(x, top_db=35)
        pad = int(0.05 * SR)
        x = np.pad(x, (pad, pad)).astype(np.float32)
        dur = len(x) / SR
        if not 0.8 <= dur <= 12.0:
            dropped["len"] += 1
            continue
        n_ch = len(re.sub(r"[\sัิ-ฺ็-๎]", "", text))
        if not 3.0 <= n_ch / dur <= 25.0:
            dropped["rate"] += 1
            continue
        lat = encode(x, enc, pre)
        np.save(f"{a.out}/latents/{uid}.npy", lat.astype(np.float16))
        carrier = " ".join("".join(codes[u] for u in w) for w in R.ipa_units(ipa))
        spk = hashlib.sha1(r["client_id"].encode()).hexdigest()[:10]
        out_rows.write(json.dumps(dict(id=uid, text=carrier, thai=text, ipa=ipa, dur=round(dur, 4),
                                       n_lat=int(lat.shape[1]), speaker=spk, age=r["age"] or "",
                                       gender=(r["gender"] or "").split("_")[0], source="cv"),
                                  ensure_ascii=False) + "\n")
        out_rows.flush()
        kept += 1
        if n % 500 == 0:
            print(f"[{a.shard}] {n}/{len(mine)} kept={kept} dropped={dropped}", flush=True)
    print(f"[{a.shard}] done kept={kept} dropped={dropped}", flush=True)


if __name__ == "__main__":
    main()
