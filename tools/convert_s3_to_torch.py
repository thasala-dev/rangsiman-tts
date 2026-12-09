"""Convert Supertonic-3 ONNX modules into trainable PyTorch modules.

    python tools/convert_s3_to_torch.py [--model-dir ~/.cache/supertonic3] [--out checkpoints/s3_torch]

Produces (torch.save of onnx2torch GraphModules):
    text_encoder.pt        text_ids, style_ttl, text_mask -> text_emb (B,256,T)
    duration_predictor.pt  text_ids, style_dp, text_mask  -> duration (B,)
    vector_field.pt        same inputs as vector_estimator.onnx, but returns the RAW
                           velocity for the internally doubled batch [cond; uncond]
                           (B*2,144,L) instead of the CFG-combined Euler step.
                           The exported ONNX does: x + (1/total_step)*(4*v_cond - 3*v_uncond).

Fixes needed for onnx2torch (verified on supertonic-3, tts.json v1.7.3):
  * opset 19 -> relabel as 17 (ops used have identical semantics)
  * Constant nodes -> initializers
  * strip trailing empty optional inputs (Clip with no max)
Parity vs onnxruntime is checked; max abs diff observed <= 7.6e-6.
"""

import argparse
import json
import os
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from onnx2torch import convert

warnings.filterwarnings("ignore")

RAW_VELOCITY = "/vector_estimator/vector_field/proj_out/Mul_output_0"


def prepare(mo: onnx.ModelProto) -> onnx.ModelProto:
    g = mo.graph
    keep = []
    for n in g.node:
        if n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].name == "value":
            g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(n.attribute[0].t), n.output[0]))
        else:
            keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    for n in g.node:
        while len(n.input) and n.input[-1] == "":
            n.input.pop()
    for o in mo.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = 17
    return mo


def cut_at(mo: onnx.ModelProto, output_name: str) -> onnx.ModelProto:
    """Keep only the nodes needed to compute `output_name`."""
    g = mo.graph
    prod = {o: n for n in g.node for o in n.output}
    need, stack = set(), [output_name]
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is None or id(n) in need:
            continue
        need.add(id(n))
        stack.extend(i for i in n.input if i)
    nodes = [n for n in g.node if id(n) in need]
    del g.node[:]
    g.node.extend(nodes)
    del g.output[:]
    g.output.append(onnx.helper.make_tensor_value_info(output_name, onnx.TensorProto.FLOAT, None))
    used = {i for n in nodes for i in n.input}
    inputs = [i for i in g.input if i.name in used]
    del g.input[:]
    g.input.extend(inputs)
    return mo


def sample_feeds(d):
    st = json.load(open(f"{d}/voice_styles/F1.json"))
    arr = lambda v: np.array(v["data"], dtype=np.float32).reshape(v["dims"])
    style_ttl, style_dp = arr(st["style_ttl"]), arr(st["style_dp"])
    idx = json.load(open(f"{d}/onnx/unicode_indexer.json"))
    ids = np.array([[idx[ord(c)] for c in "<en>Hello there, this is a parity test.</en>"]], np.int64)
    tm = np.ones((1, 1, ids.shape[1]), np.float32)
    te = ort.InferenceSession(f"{d}/onnx/text_encoder.onnx").run(
        None, dict(text_ids=ids, style_ttl=style_ttl, text_mask=tm))[0]
    L = 100
    return {
        "text_encoder": dict(text_ids=ids, style_ttl=style_ttl, text_mask=tm),
        "duration_predictor": dict(text_ids=ids, style_dp=style_dp, text_mask=tm),
        "vector_estimator": dict(
            noisy_latent=np.random.default_rng(0).standard_normal((1, 144, L)).astype(np.float32),
            text_emb=te, style_ttl=style_ttl, latent_mask=np.ones((1, 1, L), np.float32),
            text_mask=tm, current_step=np.array([2.0], np.float32),
            total_step=np.array([8.0], np.float32)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/.cache/supertonic3"))
    ap.add_argument("--out", default="checkpoints/s3_torch")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    feeds = sample_feeds(a.model_dir)

    for name in ("text_encoder", "duration_predictor", "vector_estimator"):
        path = f"{a.model_dir}/onnx/{name}.onnx"
        fd = feeds[name]
        sess = ort.InferenceSession(path)
        in_names = [i.name for i in sess.get_inputs()]
        ref = sess.run(None, fd)[0]
        mod = convert(prepare(onnx.load(path)))
        out = mod(*[torch.from_numpy(fd[n]) for n in in_names])
        out = out[0] if isinstance(out, (list, tuple)) else out
        diff = float(np.abs(out.detach().numpy() - ref).max())
        print(f"{name:20s} parity max|torch-ort| = {diff:.2e}")
        if name != "vector_estimator":
            torch.save(mod, f"{a.out}/{name}.pt")
            continue

        # Raw velocity sub-graph; verify it reproduces the CFG Euler step.
        vf_onnx = cut_at(prepare(onnx.load(path)), RAW_VELOCITY)
        vf = convert(vf_onnx)
        vf_in = [i.name for i in vf_onnx.graph.input]
        v = vf(*[torch.from_numpy(fd[n]) for n in vf_in])
        v = v[0] if isinstance(v, (list, tuple)) else v
        B = fd["noisy_latent"].shape[0]
        v_c, v_u = v[:B], v[B:2 * B]
        step = torch.from_numpy(fd["noisy_latent"]) + (4 * v_c - 3 * v_u) / float(fd["total_step"][0])
        step = step * torch.from_numpy(fd["latent_mask"])
        print(f"{'vector_field (raw v)':20s} inputs={vf_in}  out={tuple(v.shape)}  "
              f"CFG-reconstruction diff = {float((step.detach().numpy() - ref).__abs__().max()):.2e}")
        torch.save(vf, f"{a.out}/vector_field.pt")
    print("saved to", a.out)


if __name__ == "__main__":
    main()
