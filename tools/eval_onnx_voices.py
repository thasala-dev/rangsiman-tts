"""Thai CER per voice for an exported Rangsiman TTS ONNX folder, run through the stock `supertonic` runtime.
These are the numbers published in the model card and on the project page.

    python tools/eval_onnx_voices.py --model export/rangsiman-tts --out runs/final/onnx_int8
"""

import argparse
import json
import os
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from supertonic import TTS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thai_frontend import normalize_thai  # noqa: E402

VOICES = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voices", nargs="+", default=VOICES)
    ap.add_argument("--speed", type=float, default=None, help="runtime speed (default: supertonic's 1.05)")
    ap.add_argument("--sents", default=os.path.join(ROOT, "thai_test/sentences.txt"))
    ap.add_argument("--phonemes", action="store_true", help="feed rangsiman_g2p phoneme carriers (stage D)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sents = [l.strip() for l in open(a.sents, encoding="utf-8") if l.strip()]
    tts = TTS(model_dir=a.model, auto_download=False)
    from faster_whisper import WhisperModel
    asr = WhisperModel("medium", device="cpu", compute_type="int8")
    clean = lambda t: re.sub(r"[\s,.!?ๆ\-\"']", "", normalize_thai(t))
    res, synth_t, audio_s = {}, 0.0, 0.0
    for v in a.voices:
        st = tts.get_voice_style(v)
        cers = []
        for i, s in enumerate(sents, 1):
            np.random.seed(0)
            t0 = time.time()
            kw = {} if a.speed is None else {"speed": a.speed}
            t = normalize_thai(s)
            if a.phonemes:
                from rangsiman_g2p import thai_to_phonemes
                t = thai_to_phonemes(t, normalize=False)
            w, _ = tts.synthesize(t, voice_style=st, lang="na", **kw)
            synth_t += time.time() - t0
            w = np.asarray(w).squeeze()
            audio_s += len(w) / 44100
            f = f"{a.out}/{v}_{i:02d}.wav"
            sf.write(f, w, 44100)
            from scipy.signal import resample_poly  # numpy input: newer PyAV breaks faster-whisper file decoding
            w16 = resample_poly(w.astype(np.float32), 16000, 44100).astype(np.float32)
            hyp = "".join(x.text for x in asr.transcribe(w16, beam_size=5, language="th")[0])
            cers.append(min(jiwer.cer(clean(s), clean(hyp)), 1.5) if clean(hyp) else 1.0)
        res[v] = round(float(np.mean(cers)), 3)
        print(f"{v} CER={res[v]:.3f}", flush=True)
    mean = round(float(np.mean(list(res.values()))), 3)
    out = dict(cer_by_voice=res, mean=mean, synth_sec_per_sentence=round(synth_t / (len(sents) * len(a.voices)), 3),
               rtf=round(synth_t / audio_s, 4))
    json.dump(out, open(f"{a.out}/result.json", "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
