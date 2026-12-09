"""Prepare the in-browser demo (docs/demo) for Rangsiman TTS.

1. Copies the Thai front-end (rangsiman_g2p.py, thai_frontend.py, rangsiman_phonemes.json) to docs/demo/py,
   where Pyodide loads it next to web_g2p.py.
2. Builds onnx_web/vector_estimator.onnx in the release folder: weight-only int8 (DequantizeLinear -> fp32
   MatMul/Conv) from the fp32 export. Same download size as the dynamic-int8 file, but about 2x faster in
   ONNX Runtime Web (WebAssembly has no fast integer GEMM) and the same CER (0.054 vs 0.054-0.070 on
   4 voices x 20 sentences). Upload it with the model; docs/demo/worker.js pins the model revision.

    python tools/build_web_demo.py --fp32 export/rangsiman-tts-fp32 --release export/rangsiman-tts
"""
import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", default="export/rangsiman-tts-fp32")
    ap.add_argument("--release", default="export/rangsiman-tts")
    a = ap.parse_args()
    for f in ("rangsiman_g2p.py", "thai_frontend.py", "rangsiman_phonemes.json"):
        shutil.copy(os.path.join(ROOT, f), os.path.join(ROOT, "docs/demo/py", f))
    from compress_rangsiman import weight_only_int8
    os.makedirs(f"{a.release}/onnx_web", exist_ok=True)
    out = f"{a.release}/onnx_web/vector_estimator.onnx"
    weight_only_int8(f"{a.fp32}/onnx/vector_estimator.onnx", out)
    print(f"front-end copied to docs/demo/py; {out}: {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
