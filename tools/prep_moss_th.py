"""Commercial retrain data: Rangsiman MOSS TTS synthetic Thai -> Supertonic latents (Rangsiman TTS).

Source: the Thai clips of the Rangsiman MOSS distillation set (MOSS-TTS v1.5 teacher, Apache-2.0; six voices
designed with MOSS-VoiceGenerator, no real speakers; sentences from the Common Voice sentence collector, CC0).
Every clip is encoded with our own speech encoder (runs/own_enc4, trained only on CC0 audio and Supertonic-3's
own latents), so nothing non-commercial enters the latent targets.

Writes two datasets that share one latent folder:
    <out>     text = Thai letters (no spaces), for stages A and B
    <out>_ph  text = phoneme carriers (rangsiman_g2p), for the G2P stage

    python tools/prep_moss_th.py --src /work/data/distill --encoder runs/own_enc4/encoder-best.pt \
        --osttts-src ext/open-supertonic-tts/src --out data/moss_th --shard 0 --nshards 4
    python tools/prep_moss_th.py --merge --out data/moss_th --nshards 4
"""

import argparse
import hashlib
import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import librosa  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rangsiman_g2p as R  # noqa: E402
from thai_frontend import normalize_thai  # noqa: E402

BAD_IPA = re.compile(r"[฀-๿0-9]")
SR = 44100


def rows_of(src, splits=("train_v0.2", "val")):
    out = []
    for split in splits:
        p = f"{src}/{split}.jsonl"
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("lang") == "th":
                out.append(r)
    seen, uniq = set(), []
    for r in out:
        if r["wav"] not in seen:
            seen.add(r["wav"])
            uniq.append(r)
    return sorted(uniq, key=lambda r: r["wav"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/work/data/distill")
    ap.add_argument("--encoder")
    ap.add_argument("--osttts-src")
    ap.add_argument("--out", default="data/moss_th")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n-val", type=int, default=60)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["train_v0.2", "val"], help="distill jsonl files to read")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/latents", exist_ok=True)

    if a.merge:
        rows = []
        for s in range(a.nshards):
            rows += [json.loads(l) for l in open(f"{a.out}/rows_{s}.jsonl", encoding="utf-8")]
        rows.sort(key=lambda r: r["id"])
        # val: whole sentences held out (all voices of a sentence go to the same split)
        sents = sorted({r["sent"] for r in rows}, key=lambda s: hashlib.sha1(s.encode()).hexdigest())
        val_s, n = set(), 0
        for s in sents:
            if n >= a.n_val:
                break
            val_s.add(s)
            n += sum(1 for r in rows if r["sent"] == s)
        ph = a.out + "_ph"
        os.makedirs(ph, exist_ok=True)
        if not os.path.exists(f"{ph}/latents"):
            os.symlink(os.path.abspath(f"{a.out}/latents"), f"{ph}/latents")
        for name, part in (("train", [r for r in rows if r["sent"] not in val_s]),
                           ("val", [r for r in rows if r["sent"] in val_s])):
            with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f, \
                    open(f"{ph}/{name}.jsonl", "w", encoding="utf-8") as g:
                for r in part:
                    f.write(json.dumps(dict(r, text=r["thai_ns"]), ensure_ascii=False) + "\n")
                    g.write(json.dumps(dict(r, text=r["carrier"]), ensure_ascii=False) + "\n")
        by_v = {}
        for r in rows:
            by_v[r["speaker"]] = by_v.get(r["speaker"], 0) + r["dur"]
        print(f"merged rows={len(rows)} hours={sum(r['dur'] for r in rows) / 3600:.2f} val_sents={len(val_s)} "
              f"per_voice_h={ {k: round(v / 3600, 2) for k, v in sorted(by_v.items())} }")
        return

    import torch
    from phase1_encoder_check import encode, load_encoder
    enc, pre = load_encoder(a.encoder, a.osttts_src)
    enc, pre = enc.to(a.device), pre.to(a.device)
    if a.device != "cpu":  # phase1 encode() builds its input on the CPU
        enc_cpu = enc

        def enc_dev(x):
            return enc_cpu(x.to(a.device)).cpu()
        enc_fn = enc_dev
        pre = pre.cpu()
    else:
        enc_fn = enc
    codes = R.carriers()
    rows = rows_of(a.src, a.splits)
    mine = [r for k, r in enumerate(rows) if k % a.nshards == a.shard]
    out_rows = open(f"{a.out}/rows_{a.shard}.jsonl", "a", encoding="utf-8")
    done = {p[:-4] for p in os.listdir(f"{a.out}/latents")}
    dropped = dict(text=0, g2p=0, len=0, audio=0)
    kept = 0
    for n, r in enumerate(mine, 1):
        uid = "moss_" + hashlib.sha1(r["wav"].encode()).hexdigest()[:12]
        if uid in done:
            continue
        text = normalize_thai(re.sub(r"\s+", " ", r["text"] or "").strip())
        # Thai only: the MOSS set also has Thai sentences code-mixed with English or Arabic
        if not text or re.search(r"[^\u0E00-\u0E7F\s.,!?:;()\"'\-]", text):
            dropped["text"] += 1
            continue
        ipa = R.g2p().convert(text)
        if BAD_IPA.search(ipa):
            dropped["g2p"] += 1
            continue
        try:
            x, sr = librosa.load(f"{a.src}/{r['wav']}", sr=None, mono=True)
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
        with torch.no_grad():
            lat = encode(x, enc_fn, pre)
        np.save(f"{a.out}/latents/{uid}.npy", lat.astype(np.float16))
        carrier = " ".join("".join(codes[u] for u in w) for w in R.ipa_units(ipa))
        out_rows.write(json.dumps(dict(id=uid, thai=text, thai_ns=re.sub(r"\s+", "", text), carrier=carrier,
                                       ipa=ipa, sent=r["text"], dur=round(dur, 4), n_lat=int(lat.shape[1]),
                                       speaker=r["speaker"], source="moss_synth", license="Apache-2.0"),
                                  ensure_ascii=False) + "\n")
        out_rows.flush()
        kept += 1
        if n % 500 == 0:
            print(f"[{a.shard}] {n}/{len(mine)} kept={kept} dropped={dropped}", flush=True)
    print(f"[{a.shard}] done kept={kept} dropped={dropped}", flush=True)


if __name__ == "__main__":
    main()
