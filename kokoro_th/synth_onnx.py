"""Every test sentence in every voice from an ONNX file; then score with rescore.py. Also prints the speed.

    python kokoro_th/synth_onnx.py kokoro_th/runs/onnx/model_w8.onnx kokoro_th/runs/onnx/all_w8 [--speed 0.87] [--threads 4] [--first N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from th_text import tokenize  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--test", default="/work/rts/thai_test/sentences_80.txt")
    ap.add_argument("--speed", type=float, default=0.87)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--first", type=int, default=1000)
    a = ap.parse_args()
    o = ort.SessionOptions()
    o.intra_op_num_threads = a.threads
    o.add_session_config_entry("session.disable_quant_qdq", "1")  # turns the int8 weights back into float once, at load
    t0 = time.time()
    S = ort.InferenceSession(a.model, o, providers=["CPUExecutionProvider"])
    load, V = time.time() - t0, np.load(os.path.dirname(a.model) + "/voices.npz")
    os.makedirs(a.out, exist_ok=True)
    rows, busy = [], 0
    for i, t in enumerate([l.strip() for l in open(a.test, encoding="utf-8") if l.strip()][: a.first]):
        ids = np.array([[0, *tokenize(t), 0]], np.int64)
        for v in V.files:
            t1 = time.time()
            w = S.run(["waveform"], dict(input_ids=ids, style=V[v], speed=np.array([a.speed], np.float32)))[0]
            busy += time.time() - t1
            sf.write(f"{a.out}/{i + 1:02d}_{v}.wav", w, 24000)
            rows.append(dict(i=i, v=v, t=t, sec=round(len(w) / 24000, 2)))
    json.dump(rows, open(a.out + "/cer.json", "w"), ensure_ascii=False, indent=1)
    sec = sum(r["sec"] for r in rows)
    print(os.path.basename(a.model), f"load {load:.1f} s, {sec:.0f} s of audio, RTF {busy / sec:.3f} on {a.threads} threads")
