"""Every test sentence in every voice from one saved EMA checkpoint, on CPU; then score with rescore.py.

    python kokoro_th/synth_all.py kokoro_th/runs/trial/ema_24000.pt kokoro_th/runs/trial/all_24000 [speed]
"""
import json
import os
import sys
import time

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import VOICES, Net  # noqa: E402
from th_text import tokenize  # noqa: E402

TEST = "/work/rts/thai_test/sentences_80.txt"

if __name__ == "__main__":
    ck, out = sys.argv[1:3]
    speed = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    torch.set_num_threads(6)
    torch.manual_seed(0)
    net = Net("/work/kokoro_th/base")
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["net"])
    net.eval()
    os.makedirs(out, exist_ok=True)
    rows, t0 = [], time.time()
    for i, t in enumerate(l.strip() for l in open(TEST, encoding="utf-8") if l.strip()):
        ids = tokenize(t)
        for k, v in enumerate(VOICES):
            w = net.synth(ids, k, speed).numpy()
            sf.write(f"{out}/{i + 1:02d}_{v}.wav", w, 24000)
            rows.append(dict(i=i, v=v, t=t, sec=round(len(w) / 24000, 2)))
    json.dump(rows, open(out + "/cer.json", "w"), ensure_ascii=False, indent=1)
    print("audio", round(sum(r["sec"] for r in rows)), "s in", round(time.time() - t0), "s")
