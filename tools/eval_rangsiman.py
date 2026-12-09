"""Evaluate a Rangsiman TTS checkpoint (trainable state from train_stage_a.py).

  * synthesizes thai_test/sentences.txt (same 20 sentences as the frontend experiments)
  * Whisper-medium forced-Thai CER per sentence
  * tone test: F0 contours of คา ข่า ค่า ค้า ขา (mid, low, falling, high, rising)

    python tools/eval_rangsiman.py --state runs/stage_a/trainable_03000.pt --out runs/stage_a/eval_03000
"""

import argparse
import json
import os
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

from thai_frontend import normalize_thai  # noqa: E402
from train_stage_a import MODEL_DIR, SR, Model, synthesize  # noqa: E402


def f0_track(x, sr):
    x = x.astype(np.float64)
    hop, win = int(sr * 0.01), int(sr * 0.04)
    lo, hi = int(sr / 400), int(sr / 70)
    f0 = []
    for st in range(0, len(x) - win, hop):
        fr = x[st:st + win] - x[st:st + win].mean()
        if np.sqrt((fr ** 2).mean()) < 0.02 * np.abs(x).max():
            f0.append(np.nan)
            continue
        ac = np.correlate(fr, fr, "full")[win - 1:]
        ac /= ac[0] + 1e-9
        lag = lo + np.argmax(ac[lo:hi])
        f0.append(sr / lag if ac[lag] > 0.45 else np.nan)
    return np.array(f0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints/s3_torch"))
    ap.add_argument("--whisper", default="medium")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--phonemes", action="store_true", help="feed rangsiman_g2p phoneme carriers (stage D)")
    a = ap.parse_args()
    if a.phonemes:
        from rangsiman_g2p import thai_to_phonemes
        front = lambda t: thai_to_phonemes(t, normalize=False)
    else:
        front = lambda t: t
    os.makedirs(a.out, exist_ok=True)

    model = Model(a.ckpt, a.device, "F1")
    state = torch.load(a.state, map_location="cpu", weights_only=False)
    if "selection" in state:  # stage B checkpoint
        from train_stage_b import keep_dp, keep_te, keep_vf, onnx_names, promote
        for key, mod, f, keep in (("te", model.te, "text_encoder", keep_te),
                                  ("dp", model.dp, "duration_predictor", keep_dp),
                                  ("vf", model.vf, "vector_estimator", keep_vf)):
            promote(mod, onnx_names(f"{MODEL_DIR}/onnx/{f}.onnx"), keep)
            missing = set(state[key]) - set(mod.state_dict())
            assert not missing, f"{key}: missing {list(missing)[:3]}"
            mod.load_state_dict(state[key], strict=False)
        with torch.no_grad():
            model.style_ttl.copy_(state["style_ttl"].to(a.device))
            model.style_dp.copy_(state["style_dp"].to(a.device))
            assert "emb_te" in state, "checkpoint lacks Thai embeddings (pre-fix stage B save)"
            model.emb_te.copy_(state["emb_te"].to(a.device))
            model.emb_dp.copy_(state["emb_dp"].to(a.device))
    else:
        model.load_trainable(state)
    proc = UnicodeProcessor(f"{MODEL_DIR}/onnx/unicode_indexer.json")
    voc = ort.InferenceSession(f"{MODEL_DIR}/onnx/vocoder.onnx")

    sents = [l.strip() for l in open(os.path.join(ROOT, "thai_test/sentences.txt"), encoding="utf-8") if l.strip()]
    texts = [normalize_thai(s) for s in sents]
    wavs = []
    for i in range(0, len(texts), 5):
        wavs += synthesize(model, proc, [front(t) for t in texts[i:i + 5]], voc)

    from faster_whisper import WhisperModel
    asr = WhisperModel(a.whisper, device="cpu", compute_type="int8")
    clean = lambda t: re.sub(r"[\s,.!?ๆ\-\"']", "", normalize_thai(t))
    res = []
    for i, (s, w) in enumerate(zip(sents, wavs), 1):
        f = f"{a.out}/{i:02d}.wav"
        sf.write(f, w, SR)
        segs, _ = asr.transcribe(f, beam_size=5, language="th")
        hyp = "".join(x.text for x in segs).strip()
        cer = min(jiwer.cer(clean(s), clean(hyp)), 1.5) if clean(hyp) else 1.0
        res.append(dict(i=i, text=s, asr=hyp, cer=round(cer, 3), dur=round(len(w) / SR, 2)))
        print(f"{i:02d} CER={cer:.2f} dur={len(w) / SR:.1f}s | {s[:30]} | ASR: {hyp[:40]}", flush=True)
    mean_cer = float(np.mean([r["cer"] for r in res]))
    print(f"\nmean CER = {mean_cer:.3f}  median = {float(np.median([r['cer'] for r in res])):.3f}")

    print("\n=== tone test (semitones rel. to mean: start / mid / end) ===")
    tone = []
    words = [("คา", "mid"), ("ข่า", "low"), ("ค่า", "falling"), ("ค้า", "high"), ("ขา", "rising")]
    tw = synthesize(model, proc, [front(w) for w, _ in words], voc)
    tracks = {}
    for (w, tn), x in zip(words, tw):
        sf.write(f"{a.out}/tone_{tn}.wav", x, SR)
        f = f0_track(np.asarray(x), SR)
        tracks[tn] = f[~np.isnan(f)]
    allv = np.concatenate([v for v in tracks.values() if len(v)])
    ref = allv.mean() if len(allv) else 1.0
    for (w, tn) in words:
        f = tracks[tn]
        if len(f) < 6:
            print(f"{tn:8s} {w}: too few voiced frames")
            continue
        st = 12 * np.log2(f / ref)
        n = len(st)
        s0, s1, s2 = st[: n // 4].mean(), st[n // 3: 2 * n // 3].mean(), st[-n // 4:].mean()
        tone.append(dict(tone=tn, word=w, start=round(s0, 2), mid=round(s1, 2), end=round(s2, 2)))
        print(f"{tn:8s} {w}: start={s0:+5.1f} mid={s1:+5.1f} end={s2:+5.1f} slope={s2 - s0:+5.1f}")
    # ---- English retention: preset voice M1, lang=en, modified network vs original ONNX
    en_texts = ["Hello, nice to meet you. The weather is lovely today.",
                "Please remember to bring your umbrella, it might rain this afternoon.",
                "The quick brown fox jumps over the lazy dog near the river bank."]
    st = json.load(open(f"{MODEL_DIR}/voice_styles/M1.json"))
    arr = lambda v: torch.tensor(np.array(v["data"], np.float32).reshape(v["dims"])).to(a.device)
    keep_ttl, keep_dp_ = model.style_ttl.detach().clone(), model.style_dp.detach().clone()
    with torch.no_grad():
        model.style_ttl.copy_(arr(st["style_ttl"]))
        model.style_dp.copy_(arr(st["style_dp"]))
    en_w = synthesize(model, proc, en_texts, voc, lang="en")
    with torch.no_grad():
        model.style_ttl.copy_(keep_ttl)
        model.style_dp.copy_(keep_dp_)
    from supertonic import TTS
    orig = TTS()
    en_res = []
    clean_en = lambda t: re.sub(r"[^a-z]", "", t.lower())
    print("\n=== English retention (CER, preset M1) ===")
    for j, (t, w) in enumerate(zip(en_texts, en_w)):
        fm = f"{a.out}/en_{j}_modified.wav"
        sf.write(fm, w, SR)
        wo, _ = orig.synthesize(t, voice_style=orig.get_voice_style("M1"), lang="en")
        fo = f"{a.out}/en_{j}_original.wav"
        orig.save_audio(wo, fo)
        r = {}
        for tag, f in (("modified", fm), ("original", fo)):
            segs, _ = asr.transcribe(f, beam_size=5, language="en")
            hyp = "".join(x.text for x in segs).strip()
            r[tag] = round(jiwer.cer(clean_en(t), clean_en(hyp)), 3) if clean_en(hyp) else 1.0
            r[tag + "_asr"] = hyp
        en_res.append(r)
        print(f"  original={r['original']:.2f} modified={r['modified']:.2f} | {r['modified_asr'][:60]}")
    json.dump(dict(state=a.state, mean_cer=mean_cer, sentences=res, tone=tone, english=en_res),
              open(f"{a.out}/eval.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
