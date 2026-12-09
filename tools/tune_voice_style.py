"""Style-only tuning of one preset voice (network frozen), for Rangsiman TTS.

Only the voice's style vectors (style_ttl 50x256, style_dp 8x16) are trained, starting from the
Supertonic-3 preset. Batches mix:
  * self   - filtered Thai takes of this voice (tools/gen_selftrain.py candidates, CER <= --self-max-cer)
  * reh    - the original Supertonic-3 rehearsal latents of this voice (en/vi), to keep its identity
  * real   - real Thai speech (phoneme dataset), for Thai pronunciation
An L2 term keeps the vectors near the preset. The other voices are unaffected.

    python tools/tune_voice_style.py --state runs/final/rangsiman_tts_g2p_best.pt --voice F3 --out runs/style_dao
"""

import argparse
import json
import os
import random
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from supertonic.core import UnicodeProcessor  # noqa: E402

from eval_voices import load_model, set_voice  # noqa: E402
from rangsiman_g2p import thai_to_phonemes  # noqa: E402
from thai_frontend import normalize_thai  # noqa: E402
from tone_test import SETS, TONES, check, contour  # noqa: E402
from train_stage_a import MODEL_DIR, SR, Data, collate, fm_loss, synthesize  # noqa: E402


class Rows(Data):
    def __init__(self, root, rows):
        self.root, self.rows = root, rows


def evaluate(model, proc, voc, out, asr):
    sents = [l.strip() for l in open(os.path.join(ROOT, "thai_test/sentences.txt"), encoding="utf-8") if l.strip()]
    clean = lambda t: re.sub(r"[\s,.!?ๆ\-\"']", "", normalize_thai(t))
    texts = [thai_to_phonemes(normalize_thai(s), normalize=False) for s in sents]
    wavs = []
    for i in range(0, len(texts), 5):
        wavs += synthesize(model, proc, texts[i:i + 5], voc)
    cers = []
    for i, (s, w) in enumerate(zip(sents, wavs), 1):
        f = f"{out}/{i:02d}.wav"
        sf.write(f, np.asarray(w), SR)
        hyp = "".join(x.text for x in asr.transcribe(f, beam_size=5, language="th")[0]).strip()
        cers.append(min(jiwer.cer(clean(s), clean(hyp)), 1.5) if clean(hyp) else 1.0)
    ok = []
    for words in SETS:
        torch.manual_seed(0)
        tw = synthesize(model, proc, [thai_to_phonemes(w, normalize=False) for w in words], voc)
        ok += [o for o in check({t: contour(x) for t, x in zip(TONES, tw)}).values() if o is not None]
    return float(np.mean(cers)), float(np.mean(ok)) if ok else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--voice", default="F3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints/s3_torch"))
    ap.add_argument("--self", dest="self_dir", default="data/selftrain_th")
    ap.add_argument("--self-max-cer", type=float, default=0.08)
    ap.add_argument("--rehearsal", default="data/rehearsal")
    ap.add_argument("--real", default="data/tsync2_ph")
    ap.add_argument("--self-frac", type=float, default=0.45)
    ap.add_argument("--reh-frac", type=float, default=0.30)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anchor", type=float, default=1e-3, help="L2 weight toward the preset vectors")
    ap.add_argument("--dp-weight", type=float, default=0.1)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(0)
    torch.manual_seed(0)

    model, state = load_model(a.state, a.ckpt, a.device)
    for m in (model.te, model.dp, model.vf):
        for p in m.parameters():
            p.requires_grad_(False)
    model.emb_te.requires_grad_(False)
    model.emb_dp.requires_grad_(False)
    set_voice(model, a.voice, state)
    ttl0, dp0 = model.style_ttl.detach().clone(), model.style_dp.detach().clone()
    model.style_ttl.requires_grad_(True)
    model.style_dp.requires_grad_(True)
    proc = UnicodeProcessor(f"{MODEL_DIR}/onnx/unicode_indexer.json")
    voc = ort.InferenceSession(f"{MODEL_DIR}/onnx/vocoder.onnx")
    from faster_whisper import WhisperModel
    asr = WhisperModel("medium", device="cpu", compute_type="int8")

    cand = [json.loads(l) for l in open(f"{a.self_dir}/candidates.jsonl", encoding="utf-8")]
    self_rows = [r for r in cand if r["voice"] == a.voice and r["cer"] <= a.self_max_cer]
    reh = Data(a.rehearsal, "train")
    reh_rows = [r for r in reh.rows if r["voice"] == a.voice]
    real = Data(a.real, "train")
    real.rows = [r for r in real.rows if r["n_lat"] <= 150]
    srcs = [(Rows(a.self_dir, self_rows), a.self_frac), (Rows(a.rehearsal, reh_rows), a.reh_frac),
            (real, 1 - a.self_frac - a.reh_frac)]
    print(f"voice {a.voice}: self={len(self_rows)} rehearsal={len(reh_rows)} real={len(real.rows)}", flush=True)

    os.makedirs(f"{a.out}/before", exist_ok=True)
    model.te.eval(); model.dp.eval(); model.vf.eval()
    b_cer, b_tone = evaluate(model, proc, voc, f"{a.out}/before", asr)
    print(f"before: CER={b_cer:.3f} tone={b_tone:.3f}", flush=True)

    opt = torch.optim.Adam([model.style_ttl, model.style_dp], lr=a.lr)
    run = 0.0
    for step in range(1, a.steps + 1):
        u, acc = random.random(), 0.0
        for ds, frac in srcs:
            acc += frac
            if u < acc:
                break
        batch = random.sample(ds.rows, min(a.bs, len(ds.rows)))
        ids, tm, x1, lm, dur = collate(batch, ds, proc, a.device)
        loss = fm_loss(model, ids, tm, x1, lm, 4) + a.dp_weight * (model.duration(ids, tm) - dur).abs().mean()
        loss = loss + a.anchor * (((model.style_ttl - ttl0) ** 2).sum() + ((model.style_dp - dp0) ** 2).sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += float(loss)
        if step % 100 == 0:
            d = float((model.style_ttl - ttl0).norm() / ttl0.norm())
            print(f"step {step} loss={run / 100:.4f} drift={d:.3f}", flush=True)
            run = 0.0
            if a.device == "mps":
                torch.mps.empty_cache()

    os.makedirs(f"{a.out}/after", exist_ok=True)
    a_cer, a_tone = evaluate(model, proc, voc, f"{a.out}/after", asr)
    print(f"after: CER={a_cer:.3f} tone={a_tone:.3f}", flush=True)
    ttl, dp = model.style_ttl.detach().cpu(), model.style_dp.detach().cpu()
    json.dump({"style_ttl": {"data": ttl.numpy().tolist(), "dims": list(ttl.shape), "type": "float32"},
               "style_dp": {"data": dp.numpy().tolist(), "dims": list(dp.shape), "type": "float32"}},
              open(f"{a.out}/style.json", "w"))
    json.dump(dict(voice=a.voice, before=dict(cer=b_cer, tone=b_tone), after=dict(cer=a_cer, tone=a_tone),
                   self_rows=len(self_rows), steps=a.steps, anchor=a.anchor),
              open(f"{a.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
