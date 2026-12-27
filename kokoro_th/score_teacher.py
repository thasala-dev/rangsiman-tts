"""CER of every teacher clip by Whisper medium, the model behind the published scores (the clips were first filtered with
large-v3-turbo, which forgives more). Greedy, batched, on the GPU; resumable. Writes <data>/cer_medium.jsonl.

    python kokoro_th/score_teacher.py --data kokoro_th/data
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import th_text  # noqa: E402,F401  (adds the frontend to the path)
import jiwer  # noqa: E402
from common import HOP, Cache  # noqa: E402
from evaluate import clean, load_asr  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gpu-gb", type=float, default=8)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    C, out = Cache(a.data), a.data + "/cer_medium.jsonl"
    done = {json.loads(l)["n"] for l in open(out)} if os.path.exists(out) else set()
    todo = sorted((i for i in range(len(C.rows)) if i not in done), key=lambda i: len(C.rows[i]["ids"]))
    proc, m = load_asr()
    t0, k = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for s in range(0, len(todo), a.batch):
            ch = todo[s: s + a.batch]
            w = [resample_poly(np.asarray(C.wav[C.rows[i]["pos"] * HOP: (C.rows[i]["pos"] + C.rows[i]["T"]) * HOP], np.float32) / 32767, 2, 3).astype(np.float32) for i in ch]
            x = proc(w, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
            with torch.no_grad():
                g = m.generate(x, language="th", task="transcribe", num_beams=1, max_new_tokens=300)
            for i, h in zip(ch, proc.batch_decode(g, skip_special_tokens=True)):
                c = min(jiwer.cer(clean(C.rows[i]["text"]), clean(h)), 1.5) if clean(h) else 1.0
                f.write(json.dumps(dict(n=i, cer=round(c, 4), h=h), ensure_ascii=False) + "\n")
            f.flush()
            k += len(ch)
            if s // a.batch % 50 == 0:
                print(k, "of", len(todo), round(k / (time.time() - t0), 1), "clips/s", flush=True)
    R = {r["n"]: r["cer"] for r in map(json.loads, open(out, encoding="utf-8"))}
    for c in (0.01, 0.02, 0.03, 0.04, 0.05, 0.1):
        ok = [i for i in C.train if R[i] <= c]
        print(f"CER <= {c}: {len(ok)} clips {sum(C.rows[i]['T'] for i in ok) * 0.025 / 3600:.1f} h")
    print("scored all", len(R))
