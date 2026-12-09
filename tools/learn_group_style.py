"""Learn one averaged voice style from a group of speakers (network frozen), for Rangsiman TTS.

The style vectors (style_ttl 50x256, style_dp 8x16) are trained on clips from many speakers at
once (e.g. Common Voice speakers labelled age=teens, gender=female), so the result is a voice of
that group and not a copy of any one person. Speakers are capped (--per-speaker) so no one
dominates. Starts from a preset voice and reports CER, tone checks and median F0.

    python tools/learn_group_style.py --state runs/final/rangsiman_tts_g2p_best.pt \
        --data data/cv_ph --age teens --gender female --init F2 --name teen_f --out runs/style_teen_f
"""

import argparse
import collections
import json
import os
import random
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from supertonic.core import UnicodeProcessor  # noqa: E402

from eval_rangsiman import f0_track  # noqa: E402
from eval_voices import load_model, set_voice  # noqa: E402
from train_stage_a import MODEL_DIR, Data, collate, fm_loss  # noqa: E402
from tune_voice_style import evaluate  # noqa: E402


def median_f0(folder):
    import glob
    import soundfile as sf
    v = []
    for f in sorted(glob.glob(f"{folder}/[0-9][0-9].wav")):
        x, sr = sf.read(f)
        t = f0_track(x, sr)
        v += list(t[~np.isnan(t)])
    return float(np.median(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--data", default="data/cv_ph")
    ap.add_argument("--age", default="teens")
    ap.add_argument("--gender", required=True, choices=["female", "male"])
    ap.add_argument("--init", required=True, help="preset voice to start from, e.g. F2")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints/s3_torch"))
    ap.add_argument("--per-speaker", type=int, default=100)
    ap.add_argument("--min-clips", type=int, default=5, help="ignore speakers with fewer clips")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dp-weight", type=float, default=0.1)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(0)
    torch.manual_seed(0)

    data = Data(a.data, "train")
    grp = [r for r in data.rows if r.get("age") == a.age and r.get("gender") == a.gender and r["n_lat"] <= 150]
    by = collections.defaultdict(list)
    for r in grp:
        by[r["speaker"]].append(r)
    rows = []
    for spk, rs in by.items():
        if len(rs) >= a.min_clips:
            rows += rs[: a.per_speaker]
    n_spk = sum(len(rs) >= a.min_clips for rs in by.values())
    # sample speakers uniformly, then a clip: every speaker weighs the same in the average
    spk_rows = collections.defaultdict(list)
    for r in rows:
        spk_rows[r["speaker"]].append(r)
    spks = sorted(spk_rows)
    print(f"{a.name}: {a.age}/{a.gender} speakers={n_spk} clips={len(rows)} "
          f"hours={sum(r['dur'] for r in rows) / 3600:.2f}", flush=True)

    model, state = load_model(a.state, a.ckpt, a.device)
    for m in (model.te, model.dp, model.vf):
        for p in m.parameters():
            p.requires_grad_(False)
    model.emb_te.requires_grad_(False)
    model.emb_dp.requires_grad_(False)
    set_voice(model, a.init, state)
    ttl0 = model.style_ttl.detach().clone()
    model.style_ttl.requires_grad_(True)
    model.style_dp.requires_grad_(True)
    proc = UnicodeProcessor(f"{MODEL_DIR}/onnx/unicode_indexer.json")
    voc = ort.InferenceSession(f"{MODEL_DIR}/onnx/vocoder.onnx")
    from faster_whisper import WhisperModel
    asr = WhisperModel("medium", device="cpu", compute_type="int8")

    model.te.eval(); model.dp.eval(); model.vf.eval()
    opt = torch.optim.Adam([model.style_ttl, model.style_dp], lr=a.lr)
    run = 0.0
    for step in range(1, a.steps + 1):
        batch = [random.choice(spk_rows[random.choice(spks)]) for _ in range(a.bs)]
        ids, tm, x1, lm, dur = collate(batch, data, proc, a.device)
        loss = fm_loss(model, ids, tm, x1, lm, 4) + a.dp_weight * (model.duration(ids, tm) - dur).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += float(loss)
        if step % 100 == 0:
            print(f"step {step} loss={run / 100:.4f} drift={float((model.style_ttl - ttl0).norm() / ttl0.norm()):.3f}",
                  flush=True)
            run = 0.0
            if a.device == "mps":
                torch.mps.empty_cache()

    cer, tone = evaluate(model, proc, voc, a.out, asr)
    f0 = median_f0(a.out)
    print(f"{a.name}: CER={cer:.3f} tone={tone:.3f} median F0={f0:.0f} Hz", flush=True)
    ttl, dp = model.style_ttl.detach().cpu(), model.style_dp.detach().cpu()
    json.dump({"style_ttl": {"data": ttl.numpy().tolist(), "dims": list(ttl.shape), "type": "float32"},
               "style_dp": {"data": dp.numpy().tolist(), "dims": list(dp.shape), "type": "float32"}},
              open(f"{a.out}/{a.name}.json", "w"))
    json.dump(dict(name=a.name, age=a.age, gender=a.gender, init=a.init, speakers=n_spk, clips=len(rows),
                   cer=cer, tone=tone, median_f0=f0, steps=a.steps), open(f"{a.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
