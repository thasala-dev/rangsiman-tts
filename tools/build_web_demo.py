"""Prepare the in-browser demo (docs/demo) for Rangsiman TTS.

1. Copies the phoneme carrier table (rangsiman_phonemes.json) to docs/demo/g2p/data, next to the G2P data that
   tools/export_web_g2p.py writes for the JavaScript G2P in docs/demo/g2p.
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
    shutil.copy(os.path.join(ROOT, "rangsiman_phonemes.json"), os.path.join(ROOT, "docs/demo/g2p/data"))
    from compress_rangsiman import weight_only_int8
    os.makedirs(f"{a.release}/onnx_web", exist_ok=True)
    out = f"{a.release}/onnx_web/vector_estimator.onnx"
    weight_only_int8(f"{a.fp32}/onnx/vector_estimator.onnx", out)
    print(f"carriers copied to docs/demo/g2p/data; {out}: {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
