"""Compress a Supertonic-3 / Rangsiman TTS ONNX folder to ~100 MB.

Measured on the original Supertonic-3 (398 MB fp32 -> 102.2 MB):
  - text_encoder / duration_predictor / vector_estimator: onnxruntime dynamic int8, per output channel
    (v1.1: per-channel CER 0.078 vs 0.085 per-tensor, same size and speed)
    (CER unchanged, ~3x faster on CPU)
  - vocoder: weight-only int8 (per-output-channel, DequantizeLinear -> float Conv).
    Dynamic int8 on the vocoder destroys audio (CER 0.90), weight-only keeps it (SNR 20.6 dB).

  --vf-weight-only: vector_estimator weight-only int8 too. For the commercial-use edition, whose accuracy drops
    with dynamic int8 (CER 0.144 vs 0.115 weight-only on 80 sentences); same size, slower on CPU.

usage: python tools/compress_rangsiman.py SRC_MODEL_DIR DST_MODEL_DIR [--vf-weight-only]
"""
import os
import shutil
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic


def weight_only_int8(path, out, ops=("Conv", "MatMul", "Gemm"), min_size=1024):
    m = onnx.load(path)
    g = m.graph
    init = {i.name: i for i in g.initializer}
    used = {n.input[1] for n in g.node if n.op_type in ops and len(n.input) > 1 and n.input[1] in init}
    new_init, new_nodes = [], []
    for i in list(g.initializer):
        if i.name not in used:
            continue
        w = numpy_helper.to_array(i)
        if w.dtype != np.float32 or w.size < min_size:
            continue
        ax = 1 if w.ndim == 2 else 0
        red = tuple(a for a in range(w.ndim) if a != ax)
        s = np.abs(w).max(axis=red) / 127.0
        s[s == 0] = 1e-8
        shp = [1] * w.ndim
        shp[ax] = -1
        q = np.clip(np.round(w / s.reshape(shp)), -127, 127).astype(np.int8)
        g.initializer.remove(i)
        new_init += [numpy_helper.from_array(q, i.name + "_q"),
                     numpy_helper.from_array(s.astype(np.float32), i.name + "_s"),
                     numpy_helper.from_array(np.zeros_like(s, dtype=np.int8), i.name + "_z")]
        new_nodes.append(helper.make_node("DequantizeLinear", [i.name + "_q", i.name + "_s", i.name + "_z"],
                                          [i.name], axis=ax))
    g.initializer.extend(new_init)
    nodes = new_nodes + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(m, out)


def main(src, dst, vf_weight_only=False):
    shutil.copytree(src, dst, dirs_exist_ok=True)
    for f in ("text_encoder", "duration_predictor", "vector_estimator"):
        if f == "vector_estimator" and vf_weight_only:
            weight_only_int8(f"{src}/onnx/{f}.onnx", f"{dst}/onnx/{f}.onnx")
            continue
        quantize_dynamic(f"{src}/onnx/{f}.onnx", f"{dst}/onnx/{f}.onnx", weight_type=QuantType.QInt8, per_channel=True)
    weight_only_int8(f"{src}/onnx/vocoder.onnx", f"{dst}/onnx/vocoder.onnx")
    tot = 0
    for f in ("text_encoder", "duration_predictor", "vector_estimator", "vocoder"):
        sz = os.path.getsize(f"{dst}/onnx/{f}.onnx") / 1e6
        tot += sz
        print(f"{f:20s} {sz:6.1f} MB")
    print(f"{'total':20s} {tot:6.1f} MB")


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(*args[:2], vf_weight_only="--vf-weight-only" in sys.argv)
