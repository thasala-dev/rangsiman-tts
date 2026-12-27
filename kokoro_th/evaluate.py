"""Thai test sentences -> wavs + CER, measured as on the website (Whisper medium, forced Thai, digits spelled out)."""
import json
import os
import re
import time

import jiwer
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from thai_frontend import normalize_thai

TEST = "/work/rts/thai_test/sentences_80.txt"
LEAKED = {20 + i for i in (0, 1, 2, 6, 17, 22, 26, 43, 44, 51, 57)}  # in v2.0's training data; left out of the published mean
_W = None


def clean(t):
    return re.sub(r"[\s,.!?ๆ\-\"']", "", normalize_thai(t))


def load_asr(model="openai/whisper-medium"):
    """Kept on the GPU (1.5 GB). On the shared DGX the driver can report out-of-memory for a moment while the
    page cache is being given back, so loading is retried tensor by tensor."""
    global _W
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    if _W is None:
        transformers.logging.set_verbosity_error()
        m = WhisperForConditionalGeneration.from_pretrained(model, dtype=torch.float16).eval()
        for t in [*m.parameters(), *m.buffers()]:
            for k in range(30):
                try:
                    t.data = t.data.to("cuda")
                    break
                except RuntimeError:
                    if k == 29:
                        raise
                    torch.cuda.empty_cache()
                    time.sleep(2)
        _W = (WhisperProcessor.from_pretrained(model), m)
    return _W


def asr(wavs):
    """24 kHz float wavs -> Thai text."""
    proc, m = load_asr()
    out = []
    for k in range(0, len(wavs), 4):
        x = [resample_poly(w, 2, 3).astype(np.float32) for w in wavs[k: k + 4]]
        f = proc(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        with torch.no_grad():
            g = m.generate(f, language="th", task="transcribe", num_beams=5, max_new_tokens=220)
        out += proc.batch_decode(g, skip_special_tokens=True)
    return out


def score(synth, out, voices, test=TEST):
    """synth(text, voice index) -> wav. Voices take turns, so every sentence is spoken once."""
    os.makedirs(out, exist_ok=True)
    T = [l.strip() for l in open(test, encoding="utf-8") if l.strip()]
    wavs = []
    for i, t in enumerate(T):
        w = np.nan_to_num(np.asarray(synth(t, i % len(voices)), np.float32).reshape(-1))
        sf.write(f"{out}/{i + 1:02d}_{voices[i % len(voices)]}.wav", w, 24000)
        wavs.append(w)
    rows = [dict(i=i, v=voices[i % len(voices)], t=t, h=h, sec=round(len(w) / 24000, 2),
                 cer=round(min(jiwer.cer(clean(t), clean(h)), 1.5) if clean(h) else 1.0, 4)) for i, (t, w, h) in enumerate(zip(T, wavs, asr(wavs)))]
    json.dump(rows, open(out + "/cer.json", "w"), ensure_ascii=False, indent=1)
    mean = lambda f: round(float(np.mean([r["cer"] for r in rows if f(r)])), 4)  # noqa: E731
    return dict(cer80=mean(lambda r: True), cer69=mean(lambda r: r["i"] not in LEAKED), cer20=mean(lambda r: r["i"] < 20)) | {
        v: mean(lambda r: r["v"] == v) for v in voices}
