"""Smaller files from the full-precision graph.

    python kokoro_th/quantize.py kokoro_th/runs/onnx

model_w8.onnx  weights stored as int8 per output channel, computed in float32: small download, same arithmetic
model_q8.onnx  the same, with the MatMul and LSTM layers also computed in int8 (faster on some CPUs)
"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

AXIS = {"Conv": 0, "ConvTranspose": 1, "MatMul": 1, "Gemm": 0, "Gather": 0, "LSTM": 1}


def weight_only(src, dst, min_elems=1024):
    m = onnx.load(src)
    init = {i.name: i for i in m.graph.initializer}
    # weights used by several layers (ALBERT repeats one layer 12 times) reach the later ones through Identity nodes
    same = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity" and n.input[0] in init}
    body = [n for n in m.graph.node if n.output[0] not in same]
    for n in body:
        for k, i in enumerate(n.input):
            n.input[k] = same.get(i, i)
    nodes, done = [], set()
    for n in body:
        if n.op_type in AXIS:
            for k in {"LSTM": (1, 2), "Gather": (0,)}.get(n.op_type, (1,)):
                name = n.input[k] if len(n.input) > k else ""
                if name not in init or name in done:
                    continue
                w = numpy_helper.to_array(init[name])
                if w.dtype != np.float32 or w.size < min_elems or w.ndim < 2:
                    continue
                ax = AXIS[n.op_type]
                if n.op_type == "Gemm" and not any(a.name == "transB" and a.i for a in n.attribute):
                    ax = 1
                scale = np.maximum(np.abs(w).max(axis=tuple(a for a in range(w.ndim) if a != ax)) / 127, 1e-9).astype(np.float32)
                q = np.clip(np.round(w / scale.reshape([-1 if a == ax else 1 for a in range(w.ndim)])), -127, 127).astype(np.int8)
                m.graph.initializer.remove(init[name])
                m.graph.initializer.extend([numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(scale, name + "_s")])
                nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s"], [name], axis=ax, name=name + "_dq"))
                done.add(name)
    kept = sum(numpy_helper.to_array(i).nbytes for i in m.graph.initializer if i.data_type == onnx.TensorProto.FLOAT)
    del m.graph.node[:]
    m.graph.node.extend(nodes + body)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(os.path.basename(dst), round(os.path.getsize(dst) / 1e6, 1), "MB,", len(done), "weights in int8, float left", round(kept / 1e6, 1), "MB", flush=True)


if __name__ == "__main__":
    from onnxruntime.quantization import QuantType, quantize_dynamic
    d = sys.argv[1]
    weight_only(d + "/model.onnx", d + "/model_w8.onnx")
    quantize_dynamic(d + "/model.onnx", d + "/tmp_q8.onnx", op_types_to_quantize=["MatMul", "LSTM"], per_channel=True, weight_type=QuantType.QInt8,
                     extra_options=dict(MatMulConstBOnly=True))
    weight_only(d + "/tmp_q8.onnx", d + "/model_q8.onnx")
    os.remove(d + "/tmp_q8.onnx")
