"""Generate MakHam TTS (PyThaiNLP, Apache-2.0, Kokoro-82M Thai) audio for the 20 test sentences,
for comparison on the project page. Run in an environment with `pip install pythaitts pythainlp`.

    python tools/gen_makham.py --out runs/final/makham
Input text is the same normalized text Rangsiman TTS receives (thai_frontend.normalize_thai).
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thai_frontend import normalize_thai  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/final/makham"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from pythaitts import TTS
    tts = TTS(pretrained="makham")
    sents = [l.strip() for l in open(os.path.join(ROOT, "thai_test/sentences.txt"), encoding="utf-8") if l.strip()]
    times = []
    for spk in ("newvoice_female", "newvoice_male"):
        for i, s in enumerate(sents, 1):
            t0 = time.time()
            tts.tts(normalize_thai(s), speaker_idx=spk, filename=f"{a.out}/{spk}_{i:02d}.wav")
            times.append(time.time() - t0)
        print(spk, "done", flush=True)
    json.dump(dict(sec_per_sentence=round(sum(times) / len(times), 3)), open(f"{a.out}/timing.json", "w"))


if __name__ == "__main__":
    main()
