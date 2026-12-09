"""Tone test over the Supertonic-3 preset voices.

Four minimal 5-tone sets (คา/นา/มา/ลา, mid low falling high rising) are synthesized as single words
for every voice. The F0 contour of each word, measured in semitones relative to the mean of its set,
is checked against rules that hold for Thai citation tones:

  rising   end - mid  >= +1.5 st   (dips, then rises)
  falling  mid - end  >= +2.0 st   (peaks, then falls)
  high     end(high) - end(mid) >= +1.0 st
  low      mean(low) - mean(mid) <= -0.5 st
  mid      |end - start| <= 2.5 st (roughly level)

    python tools/tone_test.py --state runs/stage_d/stage_b_05000.pt --phonemes --out runs/stage_d/tone_05000
"""

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from supertonic.core import UnicodeProcessor  # noqa: E402

from eval_rangsiman import f0_track  # noqa: E402
from eval_voices import load_model, set_voice  # noqa: E402
from train_stage_a import MODEL_DIR, SR, synthesize  # noqa: E402

TONES = ["mid", "low", "falling", "high", "rising"]
SETS = [["คา", "ข่า", "ค่า", "ค้า", "ขา"],
        ["นา", "หน่า", "น่า", "น้า", "หนา"],
        ["มา", "หม่า", "ม่า", "ม้า", "หมา"],
        ["ลา", "หล่า", "ล่า", "ล้า", "หลา"]]
VOICES = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]


def contour(x):
    f = f0_track(np.asarray(x), SR)
    return f[~np.isnan(f)]


def check(tr):
    """tr: tone -> F0 array (Hz). Returns tone -> bool (None if unmeasurable)."""
    if any(len(tr[t]) < 6 for t in TONES):
        return {t: None for t in TONES}
    ref = np.concatenate([tr[t] for t in TONES]).mean()
    seg = {}
    for t in TONES:
        st = 12 * np.log2(tr[t] / ref)
        n = len(st)
        seg[t] = dict(s=st[: n // 4].mean(), m=st[n // 3: 2 * n // 3].mean(), e=st[-n // 4:].mean(), a=st.mean())
    return {
        "rising": bool(seg["rising"]["e"] - seg["rising"]["m"] >= 1.5),
        "falling": bool(seg["falling"]["m"] - seg["falling"]["e"] >= 2.0),
        "high": bool(seg["high"]["e"] - seg["mid"]["e"] >= 1.0),
        "low": bool(seg["low"]["a"] - seg["mid"]["a"] <= -0.5),
        "mid": bool(abs(seg["mid"]["e"] - seg["mid"]["s"]) <= 2.5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints/s3_torch"))
    ap.add_argument("--voices", nargs="+", default=VOICES)
    ap.add_argument("--phonemes", action="store_true")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.phonemes:
        from rangsiman_g2p import thai_to_phonemes
        front = lambda t: thai_to_phonemes(t, normalize=False)
    else:
        front = lambda t: t
    model, state = load_model(a.state, a.ckpt, a.device)
    proc = UnicodeProcessor(f"{MODEL_DIR}/onnx/unicode_indexer.json")
    voc = ort.InferenceSession(f"{MODEL_DIR}/onnx/vocoder.onnx")

    res = {}
    for v in a.voices:
        set_voice(model, v, state)
        res[v] = {t: [] for t in TONES}
        for k, words in enumerate(SETS):
            torch.manual_seed(0)
            wavs = synthesize(model, proc, [front(w) for w in words], voc)
            tr = {}
            for t, w, x in zip(TONES, words, wavs):
                sf.write(f"{a.out}/{v}_{k}_{t}.wav", np.asarray(x), SR)
                tr[t] = contour(x)
            for t, ok in check(tr).items():
                res[v][t].append(ok)
        acc = {t: np.mean([o for o in res[v][t] if o is not None]) if any(o is not None for o in res[v][t]) else float("nan")
               for t in TONES}
        print(f"{v}: " + " ".join(f"{t}={acc[t]:.2f}" for t in TONES) + f" | all={np.nanmean(list(acc.values())):.2f}",
              flush=True)
    by_tone = {t: float(np.mean([o for v in res for o in res[v][t] if o is not None])) for t in TONES}
    by_voice = {v: float(np.mean([o for t in TONES for o in res[v][t] if o is not None])) for v in res}
    overall = float(np.mean([o for v in res for t in TONES for o in res[v][t] if o is not None]))
    print("by tone: " + " ".join(f"{t}={by_tone[t]:.2f}" for t in TONES))
    print(f"overall tone accuracy = {overall:.3f}")
    json.dump(dict(state=a.state, phonemes=a.phonemes, by_tone=by_tone, by_voice=by_voice, overall=overall, raw=res),
              open(f"{a.out}/tone.json", "w"), indent=1)


if __name__ == "__main__":
    main()
