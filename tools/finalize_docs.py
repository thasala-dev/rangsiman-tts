"""Fill the model card's evaluation section and write the project page's results data.

    python tools/finalize_docs.py
Reads:
  - runs/final/onnx_g2p_int8_s10/result.json  (released G2P int8 ONNX, supertonic runtime, 20 sentences x 10 voices)
  - runs/final/onnx_int8_s10/result.json      (previous letter-input int8 model, for comparison)
  - runs/final/tone_en_g2p/eval.json          (English retention of the G2P model)
  - runs/stage_d/tone_letters/tone.json, runs/stage_d/tone_05000/tone.json  (tone test, letters vs G2P)
Writes:
  - export/rangsiman-tts/README.md, export/rangsiman-tts-fp32/README.md
  - runs/final/progress.json, runs/final/size.json (inputs for tools/build_site.py)
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: os.path.join(ROOT, p)


def main():
    onnx = json.load(open(R("runs/final/onnx_g2p_int8_s10/result.json")))
    letters = json.load(open(R("runs/final/onnx_int8_s10/result.json")))
    tl = json.load(open(R("runs/stage_d/tone_letters/tone.json")))
    tg = json.load(open(R("runs/stage_d/tone_05000/tone.json")))
    mk = json.load(open(R("runs/final/makham/result.json"))) if os.path.exists(R("runs/final/makham/result.json")) else None
    te = json.load(open(R("runs/final/tone_en_g2p/eval.json"))) if os.path.exists(R("runs/final/tone_en_g2p/eval.json")) else {}
    sys.path.insert(0, ROOT)
    from rangsiman_tts import VOICES
    label = {sid: f"{n} {th} ({sid})" for n, th, sid, _ in VOICES}
    short = {sid: n for n, _, sid, _ in VOICES}
    cer = onnx["cer_by_voice"]
    good = [short[v] for v, c in sorted(cer.items(), key=lambda x: x[1]) if c < 0.10]

    rows = "\n".join(f"| {label.get(v, v)} | {c:.3f} |" for v, c in cer.items())
    en = te.get("english", [])
    en_line = ""
    if en:
        mo = sum(r["modified"] for r in en) / len(en)
        og = sum(r["original"] for r in en) / len(en)
        en_line = (f"- **English retention** (3 sentences, voice tawan/M1): CER {mo:.2f}, compared with {og:.2f} for the original "
                   f"Supertonic-3.\n")
    mk_line = ""
    if mk:
        mk_line = (f"- **Comparison with [MakHam TTS](https://huggingface.co/pythainlp/MakHamTTS)** (PyThaiNLP, Kokoro-82M + Thai G2P): "
                   f"same sentences and same ASR, CER {mk['mean']:.3f}. MakHam is still more intelligible. "
                   f"Rangsiman is smaller (≈100 MB vs 325 MB), about 2× faster on CPU, has 10 voices and keeps Supertonic-3's other languages.\n")
    names = dict(mid="mid", low="low", falling="falling", high="high", rising="rising")
    tone_str = ", ".join(f"{names[t]} {tl['by_tone'][t]:.2f} → {tg['by_tone'][t]:.2f}" for t in names)
    md = f"""Thai intelligibility of the released int8 model, run with the stock `supertonic` runtime at `speed=1.0`. 20 test sentences, seed 0:

| Voice | CER |
|---|---|
{rows}
| **Mean** | **{onnx['mean']:.3f}** |

- **Best voices:** {', '.join(good)}, each with CER below 0.10. dao (F3) is the weakest Thai voice.
- **G2P vs letter input:** the previous letter-input model scored mean CER {letters['mean']:.3f} under the same conditions.
- **Tones** (`tools/tone_test.py`: 4 minimal 5-tone sets × 10 voices, rule checks on the F0 contour): {tg['overall']:.2f} of checks pass, compared with {tl['overall']:.2f} for letter input. By tone: {tone_str}. The low tone is the weakest.
- **Progress:** the original Supertonic-3 fed Thai script scores CER 0.88. The best romanization frontend, without training, scores 0.36–0.39.
- **Speed:** {onnx['synth_sec_per_sentence']:.2f} s per sentence on CPU (Apple M4 Pro), real-time factor {onnx['rtf']:.3f}.
{en_line}{mk_line}"""
    open(R("runs/final/eval.md"), "w", encoding="utf-8").write(md)
    card = open(R("MODEL_CARD.md"), encoding="utf-8").read().replace("{{EVAL}}", md.strip())
    for d in ("export/rangsiman-tts", "export/rangsiman-tts-fp32"):
        if os.path.isdir(R(d)):
            open(R(f"{d}/README.md"), "w", encoding="utf-8").write(card)

    json.dump([
        {"name": "Supertonic-3, Thai script input", "cer": "0.88"},
        {"name": "Romanization frontend (no training)", "cer": "0.36–0.39"},
        {"name": "Stage B, TSync2 only (10 sentences)", "cer": "0.33"},
        {"name": "Rangsiman TTS, letter input (int8)", "cer": f"{letters['mean']:.3f}"},
        {"name": "Rangsiman TTS, G2P input (int8, released) ← this model", "cer": f"{onnx['mean']:.3f}"},
    ] + ([{"name": "MakHam TTS (reference, Kokoro-82M + G2P)", "cer": f"{mk['mean']:.3f}"}] if mk else []), open(R("runs/final/progress.json"), "w"), ensure_ascii=False, indent=1)
    size = lambda d: sum(os.path.getsize(R(f"{d}/onnx/{f}.onnx")) for f in
                         ("text_encoder", "duration_predictor", "vector_estimator", "vocoder")) / 1e6
    json.dump([
        {"name": "fp32", "size": f"{size('export/rangsiman-tts-fp32'):.0f} MB", "time": "≈0.85 s"},
        {"name": "int8 (released)", "size": f"{size('export/rangsiman-tts'):.0f} MB",
         "time": f"{onnx['synth_sec_per_sentence']:.2f} s", "best": True},
    ] + ([{"name": "MakHam TTS (fp32 ONNX)", "size": "325 MB", "time": f"{mk['sec_per_sentence']:.2f} s"}] if mk else []), open(R("runs/final/size.json"), "w"), ensure_ascii=False, indent=1)
    print(md)


if __name__ == "__main__":
    main()
