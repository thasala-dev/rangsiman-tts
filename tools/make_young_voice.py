"""Training takes for a younger-sounding version of a preset voice (Rangsiman TTS).

The voice reads Thai sentences (Porjai text, phoneme input); each take is shifted up with WORLD
(pitch by --semitones, spectral envelope by --formant, i.e. a shorter vocal tract), checked with
Whisper-medium and re-encoded to latents with the Supertonic speech encoder. The rows use the
self-training format, so tools/tune_voice_style.py can learn a style that speaks this way directly:

    python tools/make_young_voice.py --model export/rangsiman-tts-v1.1-fp32 --voice F2 --out data/young_f2 \
        --encoder <speech-encoder.pt> --osttts-src <open-supertonic-tts/src>
    python tools/tune_voice_style.py --state runs/stage_f/stage_b_06000.pt --voice F2 --self data/young_f2 \
        --reh-frac 0 --out runs/style_young_f2

Every take comes from the model's own preset voice, so no real person's voice is copied.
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
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pyworld as pw  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from supertonic import TTS  # noqa: E402
from thai_frontend import normalize_thai  # noqa: E402

SR = 44100


def shift(x, sr, semitones, formant):
    """Raise pitch and formants with WORLD; keeps the peak level."""
    x = x.astype(np.float64)
    f0, t = pw.harvest(x, sr, f0_floor=70, f0_ceil=600)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    k = np.arange(sp.shape[1])
    src = np.clip(k / formant, 0, len(k) - 1)  # new envelope at bin k = old envelope at k / formant
    sp = np.array([np.interp(src, k, row) for row in sp])
    ap = np.array([np.interp(src, k, row) for row in ap])
    y = pw.synthesize(f0 * 2 ** (semitones / 12), sp, ap, sr)
    return (y / max(1e-9, np.abs(y).max()) * np.abs(x).max()).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="exported fp32 model folder")
    ap.add_argument("--voice", default="F2")
    ap.add_argument("--src", default="data/porjai_ph")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--semitones", type=float, default=3.0)
    ap.add_argument("--formant", type=float, default=1.09)
    ap.add_argument("--keep-cer", type=float, default=0.1, help="latents saved up to this CER")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--osttts-src", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/latents", exist_ok=True)

    rows = [json.loads(l) for l in open(f"{a.src}/train.jsonl", encoding="utf-8")]
    rows = [r for r in rows if 15 <= len(r["thai"]) <= 70 and not re.search(r"[A-Za-z0-9]", r["thai"])]
    random.Random(0).shuffle(rows)

    from phase1_encoder_check import encode, load_encoder
    enc, pre = load_encoder(a.encoder, a.osttts_src)
    tts = TTS(model_dir=a.model, auto_download=False)
    st = tts.get_voice_style(a.voice)
    from faster_whisper import WhisperModel
    asr = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=a.threads)
    clean = lambda t: re.sub(r"[\s,.!?ๆ\-\"']", "", normalize_thai(t))

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    cand = open(f"{a.out}/candidates.jsonl", "w", encoding="utf-8")
    kept = 0
    for j, r in enumerate(rows[: a.n]):
        np.random.seed(j + 1)
        wav, dur = tts.model([r["text"]], st, total_step=a.steps, speed=1.0, lang="na")
        x = np.asarray(wav).squeeze()[: int(float(dur[0]) * SR)]
        y = shift(x, SR, a.semitones, a.formant)
        y, _ = librosa.effects.trim(y, top_db=35)
        pad = int(0.05 * SR)
        y = np.pad(y, (pad, pad)).astype(np.float32)
        sf.write(tmp, y, SR)
        hyp = "".join(s.text for s in asr.transcribe(tmp, beam_size=1, language="th")[0]).strip()
        cer = jiwer.cer(clean(r["thai"]), clean(hyp)) if clean(hyp) else 1.0
        uid = f"young_{a.voice}_{j:04d}"
        lat = encode(y, enc, pre)
        row = dict(id=uid, text=r["text"], thai=r["thai"], lang="na", voice=a.voice, dur=round(len(y) / SR, 4),
                   n_lat=int(lat.shape[1]), source="young", cer=round(cer, 4), asr=hyp, saved=cer <= a.keep_cer)
        cand.write(json.dumps(row, ensure_ascii=False) + "\n")
        cand.flush()
        if cer <= a.keep_cer:
            np.save(f"{a.out}/latents/{uid}.npy", lat.astype(np.float16))
            kept += 1
        if (j + 1) % 50 == 0:
            print(f"{j + 1}/{a.n} kept={kept}", flush=True)
    json.dump(dict(voice=a.voice, semitones=a.semitones, formant=a.formant, n=a.n, kept=kept),
              open(f"{a.out}/info.json", "w"), indent=1)
    print(f"done: {kept}/{a.n} takes kept", flush=True)


if __name__ == "__main__":
    main()
