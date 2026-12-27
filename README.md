# Rangsiman TTS

Thai text-to-speech that runs on your own computer or in the browser. Version 3 is a Thai fine-tune of [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M): 4 synthetic voices in one 83 MB ONNX file, with Thai read through a bundled phoneme-and-tone G2P.

- **Project page and live demo:** https://thasala-dev.github.io/rangsiman-tts
- **Model:** https://huggingface.co/thasaladev/rangsiman-tts (v3.0-preview, Apache-2.0, commercial use allowed)

This repository holds the code that built the model: data preparation, training, evaluation and export. Weights and data are not in this repo.

## Quick use

```bash
pip install huggingface_hub onnxruntime numpy "pythainlp>=5.0" pythaitts==1.0.0
```

```python
import sys
from huggingface_hub import snapshot_download

model_dir = snapshot_download("thasaladev/rangsiman-tts", revision="v3.0-preview")
sys.path.insert(0, model_dir)                 # the runtime ships with the model
from rangsiman_tts import RangsimanTTS

tts = RangsimanTTS()
wav, sample_rate = tts.synthesize("ราคา 1,250 บาท", voice="mint")
tts.save("out.wav", wav)
```

## Version 3 code

| Step | Script | What it does |
|---|---|---|
| Thai input | `kokoro_th/th_text.py` | Thai text to phoneme ids with tones, on a Thai token table of its own |
| Data | `kokoro_th/prep.py`, `kokoro_th/align.py` | Prepares the synthetic speech and trains an aligner on it for phoneme timing |
| Train | `kokoro_th/train.py` | Fine-tunes Kokoro-82M |
| Evaluate | `kokoro_th/evaluate.py`, `kokoro_th/rescore.py` | CER per voice; `rescore.py` is the published measure (Whisper-medium) |
| Export | `kokoro_th/export_onnx.py`, `kokoro_th/quantize.py` | One ONNX graph, then int8 weights |
| Release | `release_v3/`, `tools/build_v3_release.py` | Python runtime, model card, and the folder that goes to Hugging Face |
| Site | `docs/`, `tools/build_catalog.py` | GitHub Pages; `docs/demo/worker3.js` runs the model in the browser |

The speech was generated with MOSS-TTS v1.5 (Apache-2.0) in four voices designed with MOSS-VoiceGenerator; the text comes from the Common Voice sentence collector (CC0) and templates of our own.

# Version 2 and earlier

Versions 1 and 2 were fine-tuned from [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3). The rest of this section describes them. The v2.0 files stay on Hugging Face under the tag `v2.0-preview`.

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

To retrain v2.0, see `tools/train_v2_commercial.sh`; its model card is `MODEL_CARD_COMMERCIAL.md`.

# License

- **Code written for this project:** CC0 1.0. See [LICENSE-CODE.md](LICENSE-CODE.md), which also lists third-party code.
- **v3.0 model and voices** (Hugging Face): Apache-2.0.
- **v2.0 model:** BigScience OpenRAIL-M, inherited from Supertonic-3; its use restrictions apply and must be passed on. The retired v1.0 and v1.1 are non-commercial.

Rangsiman TTS is a community project. It is not affiliated with or endorsed by hexgrad, OpenMOSS or Supertone Inc.
