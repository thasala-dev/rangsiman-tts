# Rangsiman TTS

Thai text-to-speech built by fine-tuning [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3). It reads Thai through a bundled phoneme-and-tone G2P, speaks in Supertonic-3's 10 preset voices, is about 100 MB (int8 ONNX) and runs on CPU.

- **Project page and samples:** https://thasala-dev.github.io/rangsiman-tts
- **Model:** https://huggingface.co/thasaladev/rangsiman-tts (v2.0-preview, OpenRAIL-M: commercial use allowed, use restrictions apply)

This repository holds the code that built the model: conversion, data preparation, training, evaluation, export and compression. The code is CC0. Weights and data are not in this repo.

## Quick use

```bash
pip install supertonic huggingface_hub pythainlp pythaitts
```

```python
import sys
from huggingface_hub import snapshot_download

model_dir = snapshot_download("thasaladev/rangsiman-tts")
sys.path.insert(0, model_dir)                 # Thai front-end ships with the model
from rangsiman_tts import RangsimanTTS        # supertonic.TTS + lang="th"

tts = RangsimanTTS(model_dir=model_dir)
wav, _ = tts.synthesize("ราคา 1,250 บาท", voice_style=tts.get_voice_style("mali"), lang="th")
tts.save_audio(wav, "out.wav")
```

## Pipeline

| Step | Script | What it does |
|---|---|---|
| Convert | `tools/convert_s3_to_torch.py` | Converts the Supertonic-3 ONNX graphs to trainable PyTorch (onnx2torch with fixes). Parity ≤ 2.3e-5. |
| Encoder check | `tools/phase1_encoder_check.py` | Checks that the community speech encoder produces latents Supertonic-3's vocoder accepts (cosine 0.98). |
| Data | `tools/prep_tsync2.py`, `tools/prep_porjai.py` | Turns audio into 144-channel latents. Porjai text is un-segmented first. |
| Rehearsal | `tools/gen_rehearsal.py` | Generates latents with the original Supertonic-3 in its 10 preset voices. |
| Stage A | `tools/train_stage_a.py` | Learns Thai character embeddings and a speaker style. |
| Stage B / C / D | `tools/train_stage_b.py` | Trains the text encoder, duration predictor and vector-field attention. `--extra-data` and `--rehearsal` give stage C its mixed data; `--phonemes` switches to G2P input (stage D). |
| G2P | `rangsiman_tts.py`, `rangsiman_g2p.py`, `tools/prep_phonemes.py` | Thai → IPA (FastThaiG2P) → 50 phoneme/tone units mapped to carrier codepoints; converts the datasets. |
| Evaluate | `tools/eval_rangsiman.py`, `tools/eval_voices.py`, `tools/tone_test.py` | Whisper CER, F0 tone tests, an English-retention check, and CER per voice. |
| Export | `tools/export_rangsiman.py` | Writes trained weights back into the original ONNX graphs and adds the model card. |
| Compress | `tools/compress_rangsiman.py` | Applies int8: dynamic for the text side, weight-only for the vocoder. 398 → 102 MB. |
| Site | `tools/build_site.py`, `docs/` | Builds the GitHub Pages samples and results. |

Details, measurements and decisions are recorded in [THAI_FINETUNE_PLAN.md](THAI_FINETUNE_PLAN.md). An earlier no-training attempt, a romanization frontend, is in [FRONTEND_EXPERIMENT.md](FRONTEND_EXPERIMENT.md).

## Data

| Dataset | Use | License |
|---|---|---|
| Common Voice 17.0 Thai, 46.5 h | G2P stage | CC0 1.0 |
| Synthetic Thai speech from MOSS-TTS v1.5, 15.8 h | All stages | Generated with an Apache-2.0 model |
| Rehearsal latents from Supertonic-3, 1.6 h | G2P stage | Derived from Supertonic-3 (OpenRAIL-M) |

The retired v1.0 and v1.1 also used TSync2 (CC BY-NC-SA 3.0) and Porjai (CC BY-SA 4.0), so those versions remain non-commercial. Some scripts and notes in this repository still describe them.

To retrain the current version, see `tools/train_v2_commercial.sh`; its model card is `MODEL_CARD_COMMERCIAL.md`.

## License

- **Code in this repository:** CC0 1.0. See [LICENSE-CODE.md](LICENSE-CODE.md).
- **Model weights** (Hugging Face): BigScience OpenRAIL-M, inherited from Supertonic-3. Commercial use is allowed; the license's use restrictions apply and must be passed on. See the model card.

Rangsiman TTS is a community project. It is not affiliated with or endorsed by Supertone Inc.
