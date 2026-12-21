---
license: openrail
base_model: Supertone/supertonic-3
language:
- th
datasets:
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

# Rangsiman TTS

A Thai text-to-speech model that may be used commercially, subject to the use restrictions of the OpenRAIL-M license. It is a fine-tune of [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3), trained again from the base model without the non-commercial data used for v1.0 and v1.1.

| | |
|---|---|
| **Version** | 2.0-preview |
| **Base model** | Supertone/supertonic-3 |
| **Language** | Thai |
| **Voices** | 10 (5 female, 5 male) |
| **Thai CER** | 0.119 average over 10 voices, 69 sentences |
| **Size** | 102.5 MB, int8 ONNX |
| **License** | BigScience OpenRAIL-M: **commercial use allowed**, use restrictions apply |

> **Preview.** This version makes more pronunciation errors than the retired v1.1 (CER 0.119 against 0.091) and runs slower on CPU, in exchange for training data that allows commercial use.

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
                          voice_style=tts.get_voice_style("mali"), lang="th")
tts.save_audio(wav, "out.wav")
```

- Use `lang="th"` and `speed=1.0` (the default for Thai here).
- Thai must go through the bundled G2P. Raw Thai letters are not a supported input.
- `get_voice_style()` accepts the English name, the Thai name or the Supertonic-3 ID.
- Supertonic-3's other languages still load, but they have not been evaluated in this version.

## Voices and evaluation

Whisper-medium character error rate (CER, lower is better) on the same 69 Thai sentences, int8 ONNX, `speed=1.0`. 49 of them come from Common Voice, and none is in the training data. Figures were corrected on 21 December 2026: 11 of the original 80 sentences turned out to be in the training data and are now left out (the mean was 0.116). These numbers are not comparable with the 20-sentence results on the v1.1 card.

| Voice | ID | Gender | This version | v1.1 |
|---|---|---|---|---|
| mali มะลิ | F1 | Female | **0.070** | 0.062 |
| fah ฟ้า | F2 | Female | **0.079** | 0.060 |
| dao ดาว | F3 | Female | 0.122 | 0.200 |
| pim พิม | F4 | Female | 0.122 | 0.071 |
| nam น้ำ | F5 | Female | 0.111 | 0.077 |
| tawan ตะวัน | M1 | Male | **0.077** | 0.067 |
| khun คุณ | M2 | Male | 0.163 | 0.101 |
| krit กฤต | M3 | Male | 0.183 | 0.082 |
| nont นนท์ | M4 | Male | 0.125 | 0.079 |
| chai ชัย | M5 | Male | 0.139 | 0.111 |
| **Mean** | | | **0.119** | **0.091** |

Recommended voices: **mali, fah and tawan**. krit and khun are the weakest.

**Speed.** About 0.64 s per sentence on CPU (Apple M4 Pro), a real-time factor of about 0.20, or roughly 5× faster than real time. v1.1 takes about 0.22 s (0.07) on the same machine and sentences.

The vector estimator is stored as weight-only int8. Dynamic int8 is faster but cost too much accuracy in a test on an earlier checkpoint (CER 0.144 against 0.115).

## Training

Every stage was trained again from the original Supertonic-3 weights. No weights from Rangsiman TTS v1.0 or v1.1 were used.

| Data | Amount | Source and license |
|---|---|---|
| Common Voice 17.0 Thai | 51,324 clips, 46.5 h | Mozilla Foundation, CC0 1.0 |
| Synthetic Thai speech | 10,259 clips, 15.8 h | Generated with MOSS-TTS v1.5 (Apache-2.0) using synthetic voices; text from Common Voice (CC0) |
| Rehearsal latents | 1,500 clips, 1.6 h | Generated with the original Supertonic-3 (OpenRAIL-M) |

- **Speech encoder.** The training targets come from our own encoder, trained from random weights on Common Voice Thai and Supertonic-3's own output.
- **Not used.** TSync2 (CC BY-NC-SA) and Porjai (CC BY-SA) are not in the training data. The TH1, TH2, fahsai and tawannoi voices of v1.1 are left out because they were learned from those corpora or from v1.1.

## Limitations

- Pronunciation errors are more frequent than in v1.1, mostly with krit, khun and chai.
- Tones have not been measured for this version, and native listeners have not rated it.

## License

**Model weights: BigScience OpenRAIL-M**, the license of Supertonic-3. The license permits commercial use and does not permit the uses listed in its Attachment A. Among others, you may not:

- impersonate people without their consent
- publish generated content without saying that it is machine generated
- use the model to break the law, harass, defame or discriminate

If you distribute this model or a derivative, or offer it as a service, you must pass on the same use restrictions and a copy of the license. The full terms are in `LICENSE`.

**Changes from Supertonic-3.** The weights of `text_encoder.onnx`, `duration_predictor.onnx` and `vector_estimator.onnx` were changed by fine-tuning. All four ONNX files, including the vocoder, were compressed to int8.

**Earlier releases.** v1.0 and v1.1 are retired. They were trained on non-commercial data, so copies of them, including files in this repository's history, may still not be used commercially.

**Bundled frontend.** `rangsiman_tts.py`, `rangsiman_g2p.py`, `thai_frontend.py` and `rangsiman_phonemes.json` are CC0 1.0.

**Installed separately.** PyThaiNLP and PyThaiTTS are Apache-2.0. PyThaiTTS includes [FastThaiG2P](https://github.com/awslabs/FastThaiG2P) (Apache-2.0), whose dictionary is built from about 13,000 Wiktionary entries, about 49,000 entries generated with Claude Opus 4.6, and manual corrections. Wiktionary text is CC BY-SA. The dictionary is not included in this repository, but its pronunciations were used to prepare the training text.

This section is a summary, not legal advice.

Rangsiman TTS is an independent community project. It is not affiliated with or endorsed by Supertone.
