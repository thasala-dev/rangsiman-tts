"""Rangsiman TTS: Thai CER for each Supertonic-3 preset voice (F1-F5, M1-M5).

    python tools/eval_voices.py --state runs/stage_b2/stage_b_01000.pt --out runs/stage_b2/voices
"""

import argparse
import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from supertonic.core import UnicodeProcessor  # noqa: E402

from thai_frontend import normalize_thai  # noqa: E402
from train_stage_a import MODEL_DIR, SR, Model, synthesize  # noqa: E402

VOICES = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]


def load_model(state_path, ckpt, device):
    model = Model(ckpt, device, "F1")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if "selection" in state:
        from train_stage_b import keep_dp, keep_te, keep_vf, onnx_names, promote
        for key, mod, f, keep in (("te", model.te, "text_encoder", keep_te),
                                  ("dp", model.dp, "duration_predictor", keep_dp),
                                  ("vf", model.vf, "vector_estimator", keep_vf)):
            promote(mod, onnx_names(f"{MODEL_DIR}/onnx/{f}.onnx"), keep)
            mod.load_state_dict(state[key], strict=False)
    with torch.no_grad():
        for k in ("style_ttl", "style_dp", "emb_te", "emb_dp"):
            getattr(model, k).copy_(state[k].to(device))
    return model, state


def set_voice(model, name, state):
    with torch.no_grad():
        if name == "trained":
            model.style_ttl.copy_(state["style_ttl"].to(model.device))
            model.style_dp.copy_(state["style_dp"].to(model.device))
            return
        st = json.load(open(f"{MODEL_DIR}/voice_styles/{name}.json"))
        arr = lambda v: torch.tensor(np.array(v["data"], np.float32).reshape(v["dims"])).to(model.device)
        model.style_ttl.copy_(arr(st["style_ttl"]))
        model.style_dp.copy_(arr(st["style_dp"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints/s3_torch"))
    ap.add_argument("--voices", nargs="+", default=["trained"] + VOICES)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--sents", default=os.path.join(ROOT, "thai_test/sentences.txt"))
    ap.add_argument("--phonemes", action="store_true", help="feed rangsiman_g2p phoneme carriers (stage D)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, state = load_model(a.state, a.ckpt, a.device)
    proc = UnicodeProcessor(f"{MODEL_DIR}/onnx/unicode_indexer.json")
    voc = ort.InferenceSession(f"{MODEL_DIR}/onnx/vocoder.onnx")
    sents = [l.strip() for l in open(a.sents, encoding="utf-8") if l.strip()][:a.n]
    texts = [normalize_thai(s) for s in sents]
    if a.phonemes:
        from rangsiman_g2p import thai_to_phonemes
        texts = [thai_to_phonemes(t, normalize=False) for t in texts]
    from faster_whisper import WhisperModel
    asr = WhisperModel("medium", device="cpu", compute_type="int8")
    clean = lambda t: re.sub(r"[\s,.!?ๆ\-\"']", "", normalize_thai(t))
    summary = {}
    for v in a.voices:
        set_voice(model, v, state)
        wavs = []
        for i in range(0, len(texts), 5):
            wavs += synthesize(model, proc, texts[i:i + 5], voc)
        cers = []
        for i, (s, w) in enumerate(zip(sents, wavs), 1):
            f = f"{a.out}/{v}_{i:02d}.wav"
            sf.write(f, w, SR)
            from scipy.signal import resample_poly
            w16 = resample_poly(np.asarray(w, np.float32), 16000, SR).astype(np.float32)
            hyp = "".join(x.text for x in asr.transcribe(w16, beam_size=5, language="th")[0]).strip()
            cers.append(min(jiwer.cer(clean(s), clean(hyp)), 1.5) if clean(hyp) else 1.0)
        summary[v] = round(float(np.mean(cers)), 3)
        print(f"{v:8s} CER={summary[v]:.3f}", flush=True)
    json.dump(summary, open(f"{a.out}/voices.json", "w"), indent=1)


if __name__ == "__main__":
    main()
