"""CER exactly as published on the website: faster-whisper medium, int8 on CPU, beam 5, forced Thai.

    python kokoro_th/rescore.py kokoro_th/runs/trial/eval_4000 [--procs 5]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def work(a):
    d, rows = a
    import th_text  # noqa: F401  (adds the frontend to the path)
    import jiwer
    import numpy as np
    import soundfile as sf
    from evaluate import clean
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    W = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=2)
    out = []
    for r in rows:
        w, _ = sf.read(f"{d}/{r['i'] + 1:02d}_{r['v']}.wav", dtype="float32")
        h = "".join(x.text for x in W.transcribe(resample_poly(w, 2, 3).astype(np.float32), beam_size=5, language="th")[0])
        out.append(r | dict(h=h, cer=min(jiwer.cer(clean(r["t"]), clean(h)), 1.5) if clean(h) else 1.0))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--procs", type=int, default=5)
    a = ap.parse_args()
    rows = json.load(open(a.dir + "/cer.json"))
    with Pool(a.procs) as p:
        R = sorted((r for x in p.map(work, [(a.dir, rows[k:: a.procs]) for k in range(a.procs)]) for r in x), key=lambda r: r["i"])
    json.dump(R, open(a.dir + "/cer_fw.json", "w"), ensure_ascii=False, indent=1)
    import th_text  # noqa: F401
    from evaluate import LEAKED
    m = lambda f: round(sum(r["cer"] for r in R if f(r)) / sum(1 for r in R if f(r)), 4)  # noqa: E731
    print(a.dir, dict(cer80=m(lambda r: True), cer69=m(lambda r: r["i"] not in LEAKED), cer20=m(lambda r: r["i"] < 20)),
          {v: m(lambda r: r["v"] == v) for v in sorted({r["v"] for r in R})})
    for r in sorted(R, key=lambda r: -r["cer"])[:8]:
        print(round(r["cer"], 3), r["v"], r["t"], "|", r["h"])
