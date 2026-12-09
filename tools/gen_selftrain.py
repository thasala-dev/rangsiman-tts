"""Filtered self-training data for Rangsiman TTS (stage E).

The released G2P model speaks Thai sentences (Porjai train text, phoneme input) in every
Supertonic-3 preset voice. Each take is transcribed with Whisper-medium (forced Thai); only takes
whose transcript matches the sentence exactly (CER <= --max-cer) are kept. Thai tone errors change
the spelling (ไม่ / ไม้), so the filter also rejects many wrong tones.

Kept takes are written in the rehearsal format (latent, voice, lang="na", text = phoneme carriers),
so train_stage_b.py trains them with the fixed preset style, like the rehearsal data.

    python tools/gen_selftrain.py --model export/rangsiman-tts-fp32 --src data/porjai_ph --out data/selftrain_th
"""

import argparse
import json
import os
import random
import re
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")

import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from supertonic import TTS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from gen_rehearsal import Grab  # noqa: E402
from thai_frontend import normalize_thai  # noqa: E402

VOICES = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="exported fp32 G2P model folder")
    ap.add_argument("--src", nargs="+", default=["data/tsync2_ph", "data/porjai_ph"],
                    help="phoneme datasets with 'thai' and 'text' fields (sentences are interleaved)")
    ap.add_argument("--out", default="data/selftrain_th")
    ap.add_argument("--per-voice", type=int, default=250)
    ap.add_argument("--extra", nargs="*", default=["F3:250"], help="voice:n additional candidates")
    ap.add_argument("--max-cer", type=float, default=0.0, help="threshold for train.jsonl")
    ap.add_argument("--keep-cer", type=float, default=0.15, help="latents saved (candidates.jsonl) up to this CER")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--voices", nargs="+", default=VOICES)
    ap.add_argument("--threads", type=int, default=4, help="Whisper CPU threads (run several processes in parallel)")
    ap.add_argument("--beam", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/latents", exist_ok=True)

    rng = random.Random(1)
    pools = []
    for src in a.src:
        rs = [json.loads(l) for l in open(f"{src}/train.jsonl", encoding="utf-8")]
        rs = [r for r in rs if 15 <= len(r["thai"]) <= 70 and not re.search(r"[A-Za-z0-9]", r["thai"])]
        rng.shuffle(rs)
        pools.append(rs)
    rows = [p[i] for i in range(max(map(len, pools))) for p in pools if i < len(p)]
    plan = {v: a.per_voice for v in VOICES}
    for e in a.extra:
        v, n = e.split(":")
        plan[v] += int(n)

    tts = TTS(model_dir=a.model, auto_download=False)
    grab = Grab(tts.model.vocoder_ort)
    tts.model.vocoder_ort = grab
    from faster_whisper import WhisperModel
    asr = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=a.threads)
    clean = lambda t: re.sub(r"[\s,.!?ๆ\-\"']", "", normalize_thai(t))

    out, k, stats = [], 0, {}
    cand = open(f"{a.out}/candidates.jsonl", "w", encoding="utf-8")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    for v in a.voices:
        st = tts.get_voice_style(v)
        kept = 0
        for j in range(plan[v]):
            k = VOICES.index(v) * 1000 + j  # each voice reads different sentences
            r = rows[k % len(rows)]
            np.random.seed(k + 1)
            wav, dur = tts.model([r["text"]], st, total_step=a.steps, speed=1.0, lang="na")
            lat = grab.latent[0]
            sf.write(tmp, np.asarray(wav).squeeze(), 44100)
            segs, _ = asr.transcribe(tmp, beam_size=a.beam, language="th")
            hyp = "".join(s.text for s in segs).strip()
            ref = clean(r["thai"])
            cer = jiwer.cer(ref, clean(hyp)) if clean(hyp) else 1.0
            uid = f"st_{v}_{j:04d}"
            row = dict(id=uid, text=r["text"], thai=r["thai"], lang="na", voice=v,
                       dur=round(float(dur[0]), 4), n_lat=int(lat.shape[1]), source="selftrain")
            cand.write(json.dumps(dict(row, cer=round(cer, 4), asr=hyp, saved=cer <= a.keep_cer), ensure_ascii=False) + "\n")
            cand.flush()
            if cer > a.keep_cer:
                continue
            np.save(f"{a.out}/latents/{uid}.npy", lat.astype(np.float16))
            if cer <= a.max_cer:
                out.append(row)
                kept += 1
        stats[v] = dict(tried=plan[v], kept=kept)
        print(f"{v}: kept {kept}/{plan[v]}", flush=True)
    os.unlink(tmp)
    rng.shuffle(out)
    with open(f"{a.out}/train.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(stats, open(f"{a.out}/stats.json", "w"), indent=1)
    print(f"done: {len(out)} rows, {sum(r['dur'] for r in out) / 3600:.2f} h")


if __name__ == "__main__":
    main()
