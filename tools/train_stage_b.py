"""Rangsiman TTS: stage B fine-tuning (starts from a stage A checkpoint).

Trainable:
  * text encoder: all weights (Thai rows only of the char embedding)
  * duration predictor: all weights (Thai rows only of the char embedding)
  * vector field: attention projections + attention/norm layers of every main block
    (anonymous `onnx::MatMul_*` initializers + `*.attention*`, `*.attn*`, `*.norm*`)
  * speaker style (style_ttl, style_dp)
Frozen: vector-field ConvNeXt stacks (~59M), proj_in/out, time encoder, uncond tokens,
vocoder.

onnx2torch keeps many weights as anonymous buffers; we recover each tensor's
original ONNX name by content hash and promote the selected ones to Parameters.

    python tools/train_stage_b.py --init runs/stage_a/trainable_03000.pt --steps 5000
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from onnx import numpy_helper  # noqa: E402
from supertonic.core import UnicodeProcessor  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from train_stage_a import (EVAL_TEXTS, MODEL_DIR, SR, Data, Model, collate, fm_loss,  # noqa: E402
                           synthesize, thai_rows)


def _h(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return hashlib.md5(a.tobytes()).hexdigest() + str(a.shape)


def onnx_names(onnx_path):
    out = {}
    for i in onnx.load(onnx_path).graph.initializer:
        a = numpy_helper.to_array(i)
        if a.dtype == np.float32 and a.size > 16:
            out.setdefault(_h(a), i.name)
    return out


def promote(module, names, keep):
    """Make every float tensor whose ONNX name satisfies keep(name) a trainable Parameter.
    Returns {state_dict_key: onnx_name} of trainable tensors."""
    chosen = {}
    for mod_name, mod in module.named_modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is None or not buf.is_floating_point() or buf.numel() <= 16:
                continue
            n = names.get(_h(buf.detach().cpu().numpy()))
            if n and keep(n):
                del mod._buffers[bname]
                mod.register_parameter(bname, torch.nn.Parameter(buf.clone()))
                chosen[f"{mod_name}.{bname}".lstrip(".")] = n
        for pname, p in mod._parameters.items():
            if p is None:
                continue
            n = names.get(_h(p.detach().cpu().numpy()))
            if n and keep(n):
                p.requires_grad_(True)
                chosen[f"{mod_name}.{pname}".lstrip(".")] = n
    return chosen


def keep_te(n):
    return not n.startswith("/")            # all real weights, not folded constants


def keep_dp(n):
    return not n.startswith("/")


def keep_vf(n):
    if n.startswith("onnx::MatMul"):
        return True
    return n.startswith("vector_estimator.tts.ttl.vector_field.main_blocks") and any(
        k in n for k in (".attention", ".attn", ".norm", ".linear"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tsync2")
    ap.add_argument("--ckpt", default="checkpoints/s3_torch")
    ap.add_argument("--init", required=True, help="stage A trainable_*.pt")
    ap.add_argument("--out", default="runs/stage_b")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--expand", type=int, default=4)
    ap.add_argument("--lr-net", type=float, default=5e-5)
    ap.add_argument("--lr-emb", type=float, default=5e-4)
    ap.add_argument("--lr-style", type=float, default=1e-4)
    ap.add_argument("--dp-weight", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--resume", default=None, help="stage_b_*.pt to continue from")
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--extra-data", default=None, help="second corpus (e.g. data/porjai), own learnable style")
    ap.add_argument("--extra-frac", type=float, default=0.5, help="fraction of batches drawn from --extra-data")
    ap.add_argument("--extra-max-lat", type=int, default=150, help="drop extra-data clips longer than this (MPS memory)")
    ap.add_argument("--rehearsal", default=None, help="data/rehearsal: original S3 latents with preset voices")
    ap.add_argument("--reh-frac", type=float, default=0.2, help="fraction of batches drawn from --rehearsal")
    ap.add_argument("--phonemes", default=None,
                    help="rangsiman_phonemes.json: train phoneme-carrier rows (stage D, G2P input)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    if a.device.startswith("cuda") and os.environ.get("RTS_GPU_GB"):  # shared DGX: hard cap on our GPU memory
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ["RTS_GPU_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    os.makedirs(f"{a.out}/samples", exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)

    indexer = json.load(open(f"{MODEL_DIR}/onnx/unicode_indexer.json"))
    proc = UnicodeProcessor(f"{MODEL_DIR}/onnx/unicode_indexer.json")
    train, val = Data(a.data, "train"), Data(a.data, "val")
    model = Model(a.ckpt, a.device, "F1")
    model.load_trainable(torch.load(a.init, map_location="cpu"))

    sel = {}
    for key, mod, onnx_file, keep in (("te", model.te, "text_encoder", keep_te),
                                      ("dp", model.dp, "duration_predictor", keep_dp),
                                      ("vf", model.vf, "vector_estimator", keep_vf)):
        chosen = promote(mod, onnx_names(f"{MODEL_DIR}/onnx/{onnx_file}.onnx"), keep)
        sel[key] = chosen
        n = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        print(f"{key}: {len(chosen)} tensors trainable, {n / 1e6:.2f}M params")

    if a.resume:
        rs = torch.load(a.resume, map_location="cpu", weights_only=False)
        for key, mod in (("te", model.te), ("dp", model.dp), ("vf", model.vf)):
            missing = set(rs[key]) - set(mod.state_dict())
            assert not missing, f"{key}: {list(missing)[:3]}"
            mod.load_state_dict(rs[key], strict=False)
        with torch.no_grad():
            for k in ("style_ttl", "style_dp", "emb_te", "emb_dp"):
                if k in rs:
                    getattr(model, k).copy_(rs[k].to(a.device))
        print("resumed from", a.resume, "(embeddings from", "checkpoint)" if "emb_te" in rs else "--init)")

    # second corpus: batches come from one source at a time; the extra source gets its own
    # style (Porjai = many speakers, 16 kHz audio) so the main TSync2 style stays clean.
    extra = Data(a.extra_data, "train") if a.extra_data else None
    if extra:
        extra.rows = [r for r in extra.rows if r["n_lat"] <= a.extra_max_lat]
    main_style = (model.style_ttl, model.style_dp)
    src = rs if a.resume and "x_style_ttl" in rs else {}
    x_style = (torch.nn.Parameter(src.get("x_style_ttl", model.style_ttl.detach().cpu()).clone().to(a.device)),
               torch.nn.Parameter(src.get("x_style_dp", model.style_dp.detach().cpu()).clone().to(a.device)))

    def use_style(st):
        model.style_ttl, model.style_dp = st

    reh, reh_styles = None, {}
    if a.rehearsal:
        reh = Data(a.rehearsal, "train")
        arr = lambda v: torch.tensor(np.array(v["data"], np.float32).reshape(v["dims"])).to(a.device)
        for r in reh.rows:
            if r["voice"] not in reh_styles:
                st = json.load(open(f"{MODEL_DIR}/voice_styles/{r['voice']}.json"))
                reh_styles[r["voice"]] = (arr(st["style_ttl"]), arr(st["style_dp"]))  # fixed, not trained
        by_voice = {v: [r for r in reh.rows if r["voice"] == v] for v in reh_styles}
        print(f"rehearsal: {len(reh.rows)} rows, voices={sorted(reh_styles)} frac={a.reh_frac}")

    if extra:
        print(f"extra data: {a.extra_data} train={len(extra.rows)} frac={a.extra_frac}")

    # char embeddings: only Thai rows may change
    row_ids = thai_rows(indexer)
    eval_texts = EVAL_TEXTS
    if a.phonemes:
        ph = json.load(open(a.phonemes, encoding="utf-8"))
        prow = [indexer[ord(c)] for c in ph["units"].values()]
        fresh = not (a.resume and "phoneme_rows" in rs)
        if fresh:  # init each carrier row from the char the model already knows (k -> 'k', tones -> Thai marks)
            g = torch.Generator().manual_seed(0)
            with torch.no_grad():
                for unit, c in ph["units"].items():
                    src = indexer[ord(ph["init_from"][unit])]
                    for emb in (model.emb_te, model.emb_dp):
                        noise = torch.randn(emb.shape[1], generator=g).to(a.device) * 0.05 * emb[src].norm() / emb.shape[1] ** 0.5
                        emb[indexer[ord(c)]] = emb[src] + noise
        row_ids = sorted(set(row_ids) | set(prow))
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from rangsiman_g2p import thai_to_phonemes
        eval_texts = [thai_to_phonemes(t) for t in EVAL_TEXTS]
        print(f"phoneme mode: {len(prow)} carrier rows ({'initialised' if fresh else 'from checkpoint'})")
    rows = torch.tensor(row_ids, device=a.device)
    mask = torch.zeros(model.emb_te.shape[0], 1, device=a.device)
    mask[rows] = 1
    model.emb_te.register_hook(lambda g: g * mask)
    model.emb_dp.register_hook(lambda g: g * mask)

    emb_ids = {id(model.emb_te), id(model.emb_dp)}
    net = [p for m in (model.te, model.dp, model.vf) for p in m.parameters()
           if p.requires_grad and id(p) not in emb_ids]
    opt = torch.optim.AdamW([
        {"params": net, "lr": a.lr_net},
        {"params": [model.emb_te, model.emb_dp], "lr": a.lr_emb},
        {"params": [model.style_ttl, model.style_dp, *x_style], "lr": a.lr_style},
    ], betas=(0.9, 0.98), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(a.warmup, 1)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    vocoder = ort.InferenceSession(f"{MODEL_DIR}/onnx/vocoder.onnx")
    all_params = net + [model.emb_te, model.emb_dp, model.style_ttl, model.style_dp, *x_style]
    print(f"device={a.device} trainable total={sum(p.numel() for p in all_params) / 1e6:.2f}M")

    def save(step):
        state = dict(style_ttl=model.style_ttl.detach().cpu(), style_dp=model.style_dp.detach().cpu(),
                     emb_te=model.emb_te.detach().cpu(), emb_dp=model.emb_dp.detach().cpu())
        if extra:
            state.update(x_style_ttl=x_style[0].detach().cpu(), x_style_dp=x_style[1].detach().cpu())
        for key, mod in (("te", model.te), ("dp", model.dp), ("vf", model.vf)):
            sd = mod.state_dict()
            state[key] = {k: sd[k].detach().cpu() for k in sel[key]}
        state["selection"] = sel
        if a.phonemes:
            state["phoneme_rows"] = True
        torch.save(state, f"{a.out}/stage_b_{step:05d}.pt")

    vrows = val.rows[:32]

    def val_loss():
        g = torch.Generator(device=a.device).manual_seed(123)
        fm = dl = 0.0
        with torch.no_grad():
            for i in range(0, len(vrows), a.bs):
                ids, tm, x1, lm, dur = collate(vrows[i:i + a.bs], val, proc, a.device)
                fm += float(fm_loss(model, ids, tm, x1, lm, 4, gen=g)) * len(ids)
                dl += float((model.duration(ids, tm) - dur).abs().mean()) * len(ids)
        return fm / len(vrows), dl / len(vrows)

    log = open(f"{a.out}/log.jsonl", "a")
    v_fm, v_dl = val_loss()
    print(f"step 0 val_fm={v_fm:.4f} val_dur_L1={v_dl:.3f}s", flush=True)
    log.write(json.dumps(dict(step=0, val_fm=v_fm, val_dur=v_dl)) + "\n")
    t0, run_fm, run_dl = time.time(), 0.0, 0.0
    for step in range(1, a.steps + 1):
        model.te.train(); model.dp.train(); model.vf.train()
        u = random.random()
        if reh is not None and u < a.reh_frac:
            v = random.choice(sorted(by_voice))
            ds, batch = reh, random.sample(by_voice[v], a.bs)
            use_style(reh_styles[v])
        else:
            is_x = extra is not None and random.random() < a.extra_frac
            ds = extra if is_x else train
            use_style(x_style if is_x else main_style)
            batch = random.sample(ds.rows, a.bs)
        ids, tm, x1, lm, dur = collate(batch, ds, proc, a.device)
        lf = fm_loss(model, ids, tm, x1, lm, a.expand)
        ld = (model.duration(ids, tm) - dur).abs().mean()
        use_style(main_style)
        loss = lf + a.dp_weight * ld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        run_fm += float(lf)
        run_dl += float(ld)
        if step % 50 == 0:
            if a.device == "mps":
                torch.mps.empty_cache()
            print(f"step {step} fm={run_fm / 50:.4f} dur_L1={run_dl / 50:.3f}s "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
            run_fm = run_dl = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            model.te.eval(); model.dp.eval(); model.vf.eval()
            v_fm, v_dl = val_loss()
            print(f"== step {step} val_fm={v_fm:.4f} val_dur_L1={v_dl:.3f}s", flush=True)
            log.write(json.dumps(dict(step=step, val_fm=v_fm, val_dur=v_dl)) + "\n")
            log.flush()
            save(step)
            for j, w in enumerate(synthesize(model, proc, eval_texts, vocoder)):
                sf.write(f"{a.out}/samples/s{step:05d}_{j}.wav", w, SR)


if __name__ == "__main__":
    main()
