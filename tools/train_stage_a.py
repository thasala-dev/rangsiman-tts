"""Rangsiman TTS: stage A fine-tuning of Supertonic-3 for Thai.

Everything is frozen except:
  * the Thai rows (U+0E00-U+0E7F) of the char-embedding tables in the text
    encoder (8322x256) and the duration predictor (8322x64)
  * a new speaker style (style_ttl 1x50x256, style_dp 1x8x16) initialised from a preset

Losses
  * flow matching (t=0 noise, t=1 data, as in the exported graph):
        x_t = (1-(1-s)t) x0 + t x1,  target v = x1 - (1-s) x0,  MSE over latent_mask
    the converted vector field returns [v_cond; v_uncond]; only v_cond depends on text/style.
  * duration: L1 between predicted and real utterance duration (seconds)

    python tools/train_stage_a.py --data data/tsync2 --steps 3000
"""

import argparse
import json
import math
import os
import random
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from supertonic.core import UnicodeProcessor  # noqa: E402

MODEL_DIR = os.path.expanduser("~/.cache/supertonic3")
SR, CHUNK = 44100, 512 * 6
SIG = 1e-8
LANG = "na"


def load_module(path, device):
    m = torch.load(path, weights_only=False, map_location="cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(device).eval()


def promote_embedding(m, n_rows=8322):
    """Turn the char-embedding buffer into a Parameter (graph get_attr still works)."""
    owner = m.initializers
    for name, buf in list(owner.named_buffers(recurse=False)):
        if buf.dim() == 2 and buf.shape[0] == n_rows:
            del owner._buffers[name]
            p = torch.nn.Parameter(buf.clone())
            owner.register_parameter(name, p)
            return p
    raise RuntimeError("char embedding not found")


def thai_rows(indexer):
    return sorted({indexer[c] for c in range(0x0E00, 0x0E80) if indexer[c] != -1})


def first(x):
    return x[0] if isinstance(x, (list, tuple)) else x


class Data:
    def __init__(self, root, split):
        self.root = root
        self.rows = [json.loads(l) for l in open(f"{root}/{split}.jsonl", encoding="utf-8")]

    def latent(self, r):
        return np.load(f"{self.root}/latents/{r['id']}.npy").astype(np.float32)


def collate(rows, data, proc, device):
    if all(r.get("lang", LANG) == LANG for r in rows):
        ids, tmask = proc([r["text"] for r in rows], LANG)
    else:  # mixed languages (rehearsal rows carry their own lang tag)
        parts = [proc([r["text"]], r.get("lang", LANG)) for r in rows]
        T = max(p[0].shape[1] for p in parts)
        ids = np.zeros((len(rows), T), np.int64)
        tmask = np.zeros((len(rows), 1, T), np.float32)
        for i, (pi, pm) in enumerate(parts):
            ids[i, : pi.shape[1]] = pi[0]
            tmask[i, :, : pm.shape[2]] = pm[0]
    lats = [data.latent(r) for r in rows]
    L = max(l.shape[1] for l in lats)
    x1 = np.zeros((len(rows), 144, L), np.float32)
    lm = np.zeros((len(rows), 1, L), np.float32)
    for i, l in enumerate(lats):
        x1[i, :, : l.shape[1]] = l
        lm[i, :, : l.shape[1]] = 1
    dur = np.array([r["dur"] for r in rows], np.float32)
    t = lambda a: torch.from_numpy(a).to(device)
    return t(ids), t(tmask), t(x1), t(lm), t(dur)


class Model:
    def __init__(self, ckpt, device, init_voice):
        self.te = load_module(f"{ckpt}/text_encoder.pt", device)
        self.dp = load_module(f"{ckpt}/duration_predictor.pt", device)
        self.vf = load_module(f"{ckpt}/vector_field.pt", device)
        self.emb_te = promote_embedding(self.te)
        self.emb_dp = promote_embedding(self.dp)
        st = json.load(open(f"{MODEL_DIR}/voice_styles/{init_voice}.json"))
        arr = lambda v: torch.tensor(np.array(v["data"], np.float32).reshape(v["dims"]))
        self.style_ttl = torch.nn.Parameter(arr(st["style_ttl"]).to(device))
        self.style_dp = torch.nn.Parameter(arr(st["style_dp"]).to(device))
        self.device = device

    def text_emb(self, ids, tmask):
        B = ids.shape[0]
        return first(self.te(ids, self.style_ttl.expand(B, -1, -1), tmask))

    def duration(self, ids, tmask):
        B = ids.shape[0]
        return first(self.dp(ids, self.style_dp.expand(B, -1, -1), tmask)).reshape(B)

    def velocity(self, xt, temb, lm, tmask, t):
        B = xt.shape[0]
        v = first(self.vf(xt, temb, self.style_ttl.expand(B, -1, -1), lm, tmask,
                          t * 1000.0, torch.full_like(t, 1000.0)))
        return v[:B], v[B:2 * B]

    def trainable_state(self):
        return dict(emb_te=self.emb_te.detach().cpu(), emb_dp=self.emb_dp.detach().cpu(),
                    style_ttl=self.style_ttl.detach().cpu(), style_dp=self.style_dp.detach().cpu())

    def load_trainable(self, sd):
        with torch.no_grad():
            for k in ("emb_te", "emb_dp", "style_ttl", "style_dp"):
                getattr(self, k).copy_(sd[k].to(self.device))


def fm_loss(model, ids, tmask, x1, lm, expand, gen=None):
    temb = model.text_emb(ids, tmask)
    B = x1.shape[0]
    rep = lambda a: a.repeat_interleave(expand, 0)
    x1r, lmr, tembr, tmr = rep(x1), rep(lm), rep(temb), rep(tmask)
    t = torch.rand(B * expand, device=x1.device, generator=gen)
    x0 = torch.randn(x1r.shape, device=x1.device, generator=gen)
    tt = t.view(-1, 1, 1)
    xt = (1 - (1 - SIG) * tt) * x0 + tt * x1r
    target = x1r - (1 - SIG) * x0
    vc, _ = model.velocity(xt * lmr, tembr, lmr, tmr, t)
    return (((vc - target) ** 2) * lmr).sum() / (lmr.sum() * 144)


@torch.no_grad()
def synthesize(model, proc, texts, vocoder, steps=8, cfg=(4.0, 3.0), seed=0, lang=LANG):
    ids, tmask = proc(texts, lang)
    ids, tmask = torch.from_numpy(ids).to(model.device), torch.from_numpy(tmask).to(model.device)
    dur = model.duration(ids, tmask).clamp(min=0.5)
    temb = model.text_emb(ids, tmask)
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for i in range(len(texts)):
        L = int(math.ceil(float(dur[i]) * SR / CHUNK))
        x = torch.randn(1, 144, L, generator=g).to(model.device)
        lm = torch.ones(1, 1, L, device=model.device)
        for k in range(steps):
            t = torch.tensor([k / steps], device=model.device)
            vc, vu = model.velocity(x, temb[i:i + 1], lm, tmask[i:i + 1], t)
            x = x + (cfg[0] * vc - cfg[1] * vu) / steps
        wav = vocoder.run(None, {"latent": x.cpu().numpy()})[0].reshape(-1)
        out.append(wav[: int(float(dur[i]) * SR)])
    return out


EVAL_TEXTS = [
    "สวัสดีครับ ยินดีที่ได้รู้จัก",
    "วันนี้อากาศดีมาก เราไปเที่ยวทะเลกันเถอะ",
    "ไม้ใหม่ไม่ไหม้ ใครขายไข่ไก่",
    "ขอบคุณมากนะคะ แล้วพบกันใหม่",
    "หนังสือเล่มนี้น่าสนใจมาก",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tsync2")
    ap.add_argument("--ckpt", default="checkpoints/s3_torch")
    ap.add_argument("--out", default="runs/stage_a")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--expand", type=int, default=4, help="context-sharing batch expansion")
    ap.add_argument("--lr-emb", type=float, default=1e-3)
    ap.add_argument("--lr-style", type=float, default=3e-4)
    ap.add_argument("--dp-weight", type=float, default=0.1)
    ap.add_argument("--init-voice", default="F1")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--resume", default=None)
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
    model = Model(a.ckpt, a.device, a.init_voice)
    if a.resume:
        model.load_trainable(torch.load(a.resume, map_location="cpu"))

    rows = torch.tensor(thai_rows(indexer), device=a.device)
    mask_te = torch.zeros(model.emb_te.shape[0], 1, device=a.device)
    mask_te[rows] = 1
    model.emb_te.register_hook(lambda g: g * mask_te)
    model.emb_dp.register_hook(lambda g: g * mask_te)
    print(f"device={a.device} train={len(train.rows)} val={len(val.rows)} thai_rows={len(rows)}")
    print("thai emb norm (te) before:", float(model.emb_te[rows].norm(dim=1).mean()))

    opt = torch.optim.Adam([
        {"params": [model.emb_te, model.emb_dp], "lr": a.lr_emb},
        {"params": [model.style_ttl, model.style_dp], "lr": a.lr_style},
    ], betas=(0.9, 0.98), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    vocoder = ort.InferenceSession(f"{MODEL_DIR}/onnx/vocoder.onnx")

    # fixed validation batch for comparable losses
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
    print(f"step 0 val_fm={v_fm:.4f} val_dur_L1={v_dl:.3f}s")
    log.write(json.dumps(dict(step=0, val_fm=v_fm, val_dur=v_dl)) + "\n")
    t0, run_fm, run_dl = time.time(), 0.0, 0.0
    for step in range(1, a.steps + 1):
        batch = random.sample(train.rows, a.bs)
        ids, tm, x1, lm, dur = collate(batch, train, proc, a.device)
        lf = fm_loss(model, ids, tm, x1, lm, a.expand)
        ld = (model.duration(ids, tm) - dur).abs().mean()
        loss = lf + a.dp_weight * ld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run_fm += float(lf)
        run_dl += float(ld)
        if step % 50 == 0:
            print(f"step {step} fm={run_fm / 50:.4f} dur_L1={run_dl / 50:.3f}s "
                  f"thai_norm={float(model.emb_te[rows].norm(dim=1).mean()):.3f} "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
            run_fm = run_dl = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            v_fm, v_dl = val_loss()
            print(f"== step {step} val_fm={v_fm:.4f} val_dur_L1={v_dl:.3f}s", flush=True)
            log.write(json.dumps(dict(step=step, val_fm=v_fm, val_dur=v_dl)) + "\n")
            log.flush()
            torch.save(model.trainable_state(), f"{a.out}/trainable_{step:05d}.pt")
            for j, w in enumerate(synthesize(model, proc, EVAL_TEXTS, vocoder)):
                sf.write(f"{a.out}/samples/s{step:05d}_{j}.wav", w, SR)


if __name__ == "__main__":
    main()
