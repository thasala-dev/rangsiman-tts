---
license: openrail
base_model: Supertone/supertonic-3
language:
- th
- en
- ko
- vi
datasets:
- CMKL/Porjai-Thai-voice-dataset-central
- mozilla-foundation/common_voice_17_0
pipeline_tag: text-to-speech
tags:
- text-to-speech
- thai
- onnx
---

<p align="center">
  <img src="https://huggingface.co/thasaladev/rangsiman-tts/resolve/main/assets/banner.png" alt="Rangsiman TTS: on-device Thai text-to-speech" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/thasaladev/rangsiman-tts"><img alt="version: v1.1" src="https://img.shields.io/badge/version-v1.1-F26A1B?style=flat-square"></a>
  <a href="#license"><img alt="license: OpenRAIL-M · non-commercial" src="https://img.shields.io/badge/license-OpenRAIL--M%20%C2%B7%20non--commercial-B3261E?style=flat-square"></a>
  <a href="https://huggingface.co/Supertone/supertonic-3"><img alt="base: Supertonic-3" src="https://img.shields.io/badge/base-Supertonic--3-57534E?style=flat-square&logo=huggingface&logoColor=white"></a>
  <a href="#quick-start"><img alt="ONNX: int8" src="https://img.shields.io/badge/ONNX-int8-57534E?style=flat-square&logo=onnx&logoColor=white"></a>
  <a href="#evaluation"><img alt="Thai CER: 0.078" src="https://img.shields.io/badge/Thai%20CER-0.078-F26A1B?style=flat-square"></a>
</p>
<p align="center">
  <a href="https://thasala-dev.github.io/rangsiman-tts/tts/#demo"><img alt="Demo: Try in browser" src="https://img.shields.io/badge/Demo-Try%20in%20browser-F26A1B?style=flat-square"></a>
  <a href="https://github.com/thasala-dev/rangsiman-tts"><img alt="GitHub: Code" src="https://img.shields.io/badge/GitHub-Code-57534E?style=flat-square&logo=github&logoColor=white"></a>
  <a href="https://huggingface.co/thasaladev/rangsiman-moss-tts"><img alt="Sister model: Rangsiman MOSS TTS" src="https://img.shields.io/badge/Sister%20model-Rangsiman%20MOSS%20TTS-2E6B46?style=flat-square&logo=huggingface&logoColor=white"></a>
</p>

# Rangsiman TTS

Rangsiman TTS is a Thai fine-tune of [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3), an on-device ONNX text-to-speech model. It reads Thai as phonemes with tones and comes with twelve named Thai voices. The ONNX graph, inputs, outputs and runtime are the same as Supertonic-3, so the stock `supertonic` package loads it unchanged.

| | |
|---|---|
| **Version** | 1.1 |
| **Base model** | Supertone/supertonic-3 |
| **Languages** | Thai, plus Supertonic-3's original languages |
| **Voices** | 12 named Thai voices, plus 2 learned corpus styles |
| **Thai CER** | 0.078 average over 10 voices (int8); 0.037 for the best voices |
| **CPU speed** | 0.19 s per sentence, real-time factor 0.064 (Apple M4 Pro) |
| **Runtime** | ONNX Runtime (Python, Web) |
| **License** | BigScience OpenRAIL-M, **non-commercial use only** |

> **Non-commercial use only.** Part of the training data, the TSync2 corpus, is licensed CC BY-NC-SA, so this model may not be used commercially. See [License](#license).

## Highlights

- **Phoneme input with tones.** The bundled G2P, `rangsiman_g2p.py`, is built on PyThaiTTS's FastThaiG2P. It converts Thai text into phoneme and tone symbols for the model. It ships in the model folder, so `RangsimanTTS` only needs `lang="th"`.
- **Twelve Thai voices.** There are ten voices built on Supertonic-3's presets:
  - female: mali, fah, dao, pim, nam
  - male: tawan, khun, krit, nont, chai

  v1.1 adds two younger voices made from them: fahsai and tawannoi.
- **Original languages kept.** English, Korean and Supertonic-3's other languages still work as before.

## Quick start

```bash
pip install supertonic huggingface_hub pythainlp pythaitts
```

```python
import sys
from huggingface_hub import snapshot_download

model_dir = snapshot_download("thasaladev/rangsiman-tts")
sys.path.insert(0, model_dir)                  # bundled Thai frontend
from rangsiman_tts import RangsimanTTS

tts = RangsimanTTS(model_dir=model_dir)
wav, dur = tts.synthesize("สวัสดีครับ วันนี้อากาศดีมาก ราคา 1,250 บาท",
                          voice_style=tts.get_voice_style("fah"), lang="th")
tts.save_audio(wav, "out.wav")
```

### Usage notes

- **`RangsimanTTS` with `lang="th"`.** This is the stock `supertonic.TTS` with Thai added. The Thai text is:
  1. normalized (numbers, abbreviations)
  2. split into phrases
  3. converted to phoneme and tone symbols by the bundled G2P
  4. synthesized at `speed=1.0`

  Text in other languages (`en`, `ko`, …) passes through unchanged.
- **Plain `supertonic.TTS`.** This runtime does not accept `lang="th"`. Convert the text first and use the internal tag:
  - import: `from rangsiman_g2p import thai_to_phonemes`
  - call: `tts.synthesize(thai_to_phonemes(text), voice_style=..., lang="na", speed=1.0)`

  Raw Thai letters are not a supported input.
- **Speed.** Use 1.0 for Thai. The runtime default of 1.05 is slightly too fast and raises CER.
- **Voice names.** `get_voice_style()` accepts any of these:
  - the English name (`"mali"`)
  - the Thai name (`"มะลิ"`, with `RangsimanTTS`)
  - the Supertonic-3 ID (`"F1"`)
- **In the browser.** The [project page](https://thasala-dev.github.io/rangsiman-tts/tts/#demo) runs the model client-side with ONNX Runtime Web and a JavaScript G2P. It uses `onnx_web/vector_estimator.onnx`, a weight-only int8 copy of the vector estimator. In WebAssembly it is about 2× faster with the same accuracy. The Python runtime keeps using `onnx/`.

## Voices

The recommended voices for Thai are mali, fah, fahsai, tawan and nam, with CER around 0.04–0.05. Every voice except dao is at or below 0.10.

| Voice | ID | Gender | Notes |
|---|---|---|---|
| mali มะลิ | F1 | Female | Recommended |
| fah ฟ้า | F2 | Female | Recommended |
| dao ดาว | F3 | Female | Weakest for Thai |
| pim พิม | F4 | Female | |
| nam น้ำ | F5 | Female | Recommended |
| tawan ตะวัน | M1 | Male | Recommended |
| khun คุณ | M2 | Male | |
| krit กฤต | M3 | Male | |
| nont นนท์ | M4 | Male | |
| chai ชัย | M5 | Male | |
| fahsai ฟ้าใส | — | Female | Younger fah, about 2 semitones higher (240 Hz vs 213 Hz), same clarity (CER 0.037). Made only from fah's own voice. Recommended |
| tawannoi ตะวันน้อย | — | Male | Younger tawan, about 1.7 semitones higher (162 Hz vs 147 Hz), CER 0.049 vs 0.037. Made only from tawan's own voice |
| TH1 | — | — | Learned style of the TSync2 corpus speaker |
| TH2 | — | — | Learned average style of the Porjai corpus |

## Evaluation

The released int8 model was run with the stock `supertonic` runtime at `speed=1.0` on 20 Thai test sentences (seed 0). Intelligibility is measured as Whisper-medium character error rate (CER) on a forced-Thai transcript. Lower is better.

| Voice | CER v1.1 | CER v1.0 |
|---|---|---|
| mali มะลิ (F1) | 0.037 | 0.066 |
| fah ฟ้า (F2) | 0.037 | 0.056 |
| dao ดาว (F3) | 0.225 | 0.163 |
| pim พิม (F4) | 0.094 | 0.060 |
| nam น้ำ (F5) | 0.050 | 0.061 |
| tawan ตะวัน (M1) | 0.037 | 0.054 |
| khun คุณ (M2) | 0.100 | 0.070 |
| krit กฤต (M3) | 0.070 | 0.073 |
| nont นนท์ (M4) | 0.064 | 0.070 |
| chai ชัย (M5) | 0.069 | 0.074 |
| **Mean** | **0.078** | **0.075** |
| fahsai ฟ้าใส (new) | 0.037 | – |
| tawannoi ตะวันน้อย (new) | 0.049 | – |

- **v1.1 compared with v1.0.**
  - The mean is about level.
  - mali, fah, tawan and nam improved; dao, pim and khun got worse.
  - Before int8 compression v1.1 scores 0.065, so quantization loses most of its gain.
  - Per-output-channel int8 keeps more of the gain than per-tensor int8 (0.078 vs 0.085).
- **Tones.** The test is `tools/tone_test.py`: four minimal five-tone sets × 10 voices, with rule checks on the F0 contour of the PyTorch checkpoint.
  - 0.57 of checks pass, the same as v1.0.
  - By tone: mid 0.63, low 0.34, falling 0.53, high 0.71, rising 0.66. The low tone remains the weakest.
  - Native listeners have not yet rated the tones.
- **Younger voices.** Median F0 is 240 Hz for fahsai vs 213 Hz for fah, and 162 Hz for tawannoi vs 147 Hz for tawan.
- **Speed.** 0.19 s per sentence on CPU (Apple M4 Pro), a real-time factor of 0.064.

## Training

The model starts from Supertonic-3, with the vocoder and the speech latent space frozen.

1. **Stage A.** Trains the Thai character-embedding rows and the speaker style.
2. **Stage B.** Trains the text encoder, the duration predictor, and the attention and norm layers of the vector field (14.8 M parameters).
3. **Stage C.** Trains on mixed data, with each batch drawn from one source:
   - TSync2: 4.1 h from a single studio speaker
   - Porjai central: 21.7 h, crowd-sourced
   - rehearsal latents: 1.5 h generated by the original Supertonic-3 with its ten preset voices, so those voices keep working
4. **Stage D (G2P).** Thai text is converted to IPA with FastThaiG2P (PyThaiTTS, Apache-2.0).
   - The IPA is split into 50 units: 21 initial consonants, 3 final stops, 21 vowels and 5 tones.
   - Each unit maps to an unused codepoint already in Supertonic-3's character table, so the ONNX graph and runtime stay unchanged.
   - Training continued from stage C on the same data mix for 5,000 steps.
   - Compared with letter input, tone accuracy rose from 0.38 to 0.57 and CER fell by about 20%.
5. **Stage F (v1.1).** Adds Common Voice 17.0 Thai: 28,422 validated clips, about 26 h, many speakers, with a cap on clips per speaker.
   - Training continued from stage D for 6,000 steps.
   - Each batch was drawn 60% from Porjai and Common Voice, 20% from TSync2 and 20% from the rehearsal latents.
   - The step-6,000 checkpoint was chosen on CER and tone tests.
6. **Younger voices (v1.1).** fahsai and tawannoi were made with the network frozen; only a style was learned.
   - The source was fah's or tawan's own takes (about 270 clear takes each), shifted up 3 semitones with WORLD (pitch and formants).
   - The learned style was mixed with the original style (50% for fahsai, 70% for tawannoi) to keep clarity.
   - No other person's voice was used.

The training targets are 144-channel latents computed with the community Supertonic speech encoder. The vocoder is bit-identical between Supertonic-2 and Supertonic-3.

## Limitations

- dao (F3) is much less intelligible in Thai than the other voices.
- The low tone is the least reliable tone.
- Thai input must go through the bundled G2P; raw Thai letters are not supported.

## License

**Model weights: BigScience OpenRAIL-M.** This model is a derivative of Supertone/supertonic-3, so the use-based restrictions of the original license apply in full. See `LICENSE`.

**Non-commercial use only.** The TSync2 training data is licensed non-commercial (NC), so this model is released for non-commercial use only.

**Training data and attribution**

| Dataset | Rights holder | License |
|---|---|---|
| TSync2 corpus | NECTEC | CC BY-NC-SA 3.0 |
| Porjai Thai voice dataset (central) | CMKL University | CC BY-SA 4.0 |
| Common Voice 17.0 (Thai) | Mozilla Foundation | CC0 1.0 |

**Bundled frontend.** `rangsiman_tts.py`, `rangsiman_g2p.py`, `thai_frontend.py` and `rangsiman_phonemes.json` are released under CC0 1.0. At run time they use [PyThaiTTS](https://github.com/PyThaiNLP/pythaitts)'s FastThaiG2P (Apache-2.0) and PyThaiNLP (Apache-2.0), which are installed separately with pip.

**Code.** The training and export tools are released separately under CC0 1.0.

This section is a summary, not legal advice.

## Citation

```bibtex
@misc{rangsiman_tts_2026,
  title        = {Rangsiman TTS: a Thai fine-tune of Supertonic-3 with phoneme input},
  author       = {thasaladev},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/thasaladev/rangsiman-tts}}
}
```

Rangsiman TTS is an independent community project. It is not affiliated with or endorsed by Supertone.
