---
license: apache-2.0
base_model: hexgrad/Kokoro-82M
language:
- th
pipeline_tag: text-to-speech
library_name: onnx
tags:
- text-to-speech
- thai
- onnx
- onnxruntime-web
---

<p align="center">
  <img src="https://huggingface.co/thasaladev/rangsiman-tts/resolve/main/assets/banner.png" alt="Rangsiman TTS: on-device Thai text-to-speech" width="100%">
</p>

# Rangsiman TTS

Thai text-to-speech that runs on your own computer or in the browser, in one 83 MB ONNX file. The model, the voices and the code may be used commercially under Apache-2.0.

| | |
|---|---|
| **Version** | 3.0.2-preview. Same model and voices as 3.0-preview, with better reading of numbers, times, units, ๆ, 2,685 Thai words (3.0.1) and English words in Thai text (3.0.2) |
| **Base model** | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), fine-tuned for Thai |
| **Language** | Thai |
| **Voices** | 4 synthetic voices (2 female, 2 male), no voice cloning |
| **Thai CER** | 0.062 average over 4 voices, 69 sentences (v2.0: 0.119) |
| **Size** | 82.9 MB, int8 weights |
| **CPU speed** | 0.48 s per sentence, real-time factor 0.13 (Apple M4 Pro) |
| **Sample rate** | 24 kHz mono |
| **License** | Apache-2.0 |

> **Preview.** Scores come from an automatic transcriber. Beyond informal listening by the author, native speakers have not rated this version.

## What changed from v2.0

- **New model.** Version 3 starts from Kokoro-82M instead of Supertonic-3. It has about half the character errors of v2.0 in a smaller file.
- **Simpler license.** Apache-2.0 replaces OpenRAIL-M and its use restrictions.
- **New voices and a new Python class.** The ten v2.0 voices are gone, and `synthesize()` takes a voice name and returns `(samples, sample_rate)`. Code written for v2.0 needs changes, or can stay on the old files with `revision="v2.0-preview"`.
- **Thai only.** Supertonic-3's other languages are not included.

## Listen

| Voice | Text | Audio |
|---|---|---|
| kanya | ร้านกาแฟนี้เปิดตั้งแต่เจ็ดโมงเช้า | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-tts/resolve/main/samples/kanya.wav"></audio> |
| mint | สวัสดีค่ะ วันนี้อากาศดีมาก เราไปเที่ยวทะเลกันไหมคะ | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-tts/resolve/main/samples/mint.wav"></audio> |
| kawin | กรุณารอสักครู่ เจ้าหน้าที่กำลังตรวจสอบข้อมูล | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-tts/resolve/main/samples/kawin.wav"></audio> |
| korn | ราคาสินค้าชิ้นนี้ 1,250 บาท จัดส่งฟรีทั่วประเทศครับ | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-tts/resolve/main/samples/korn.wav"></audio> |

## Quick start

```bash
pip install huggingface_hub onnxruntime numpy "pythainlp>=5.0" pythaitts==1.0.0
```

```python
import sys
from huggingface_hub import snapshot_download

model_dir = snapshot_download("thasaladev/rangsiman-tts", revision="v3.0.2-preview")
sys.path.insert(0, model_dir)
from rangsiman_tts import RangsimanTTS

tts = RangsimanTTS()
wav, sample_rate = tts.synthesize("สวัสดีครับ วันนี้อากาศดีมาก ราคา 1,250 บาท", voice="mint")
tts.save("out.wav", wav)
```

- `speed` runs from 0.5 to 2. The default 1.0 is the pace that scored best.
- `RangsimanTTS(threads=4)` limits the CPU threads. `low_memory=True` uses about 470 MB of RAM instead of 690 MB and is slightly slower.
- Long texts are split at punctuation and spaces and joined with short pauses.

## Voices and evaluation

Character error rate (CER, lower is better) of Whisper-medium transcripts on 69 Thai sentences. Every voice reads every sentence, made with the Python runtime in this repository at the default speed.

| Voice | Gender | CER |
|---|---|---|
| korn กร | Male | 0.053 |
| mint มินต์ | Female | 0.063 |
| kanya กัญญา | Female | 0.065 |
| kawin กวิน | Male | 0.066 |
| **Mean** | | **0.062** |

Other models on the same sentences with the same measure:

| Model | CER | Size |
|---|---|---|
| [MakHamTTS](https://huggingface.co/pythainlp/MakHamTTS), mean of 2 voices | 0.052 | 326 MB (fp32) |
| MakHam Paradee | 0.058 | 8.5 MB (int8) |
| **Rangsiman TTS 3.0.2-preview** | **0.062** | 82.9 MB |
| Rangsiman TTS 2.0-preview, mean of 10 voices | 0.119 | 102.5 MB |

How to read these numbers:
- The training checkpoint and the default speed were chosen on these same sentences, so our score is slightly optimistic.
- One of the 69 sentences also occurs inside two training clips. Without it the mean is still 0.062.
- Whisper-medium misspells some Thai words even in recordings of real people. In Common Voice it wrote สถานการณ์ correctly in 0 of 12 clips. A perfect voice would not score 0.
- The model adds a little random noise, so two runs differ slightly: an earlier run of the same file scored 0.060. The full-precision checkpoint scored the same within that error.

**Speed.** On an Apple M4 Pro CPU: 0.48 s per sentence with ONNX Runtime's default threads and 0.66 s with 4 threads (20 sentences). In Chromium on the same machine with WebAssembly and 4 threads, the real-time factor is about 0.4. With one thread it is about 1.2, slower than real time.

## Files

| File | Content |
|---|---|
| `onnx/model.onnx` | The model. Weights are stored as int8 and computed in float |
| `voices.json` | One 256-number style per voice |
| `tokens.json` | Token ids: Thai consonants, final consonants, and vowels with their tone |
| `config.json` | Sample rate, and `pace`, the model speed that users see as 1.0 |
| `rangsiman_tts.py`, `rangsiman_g2p.py`, `th_fix.py`, `thai_frontend.py` | Python runtime and Thai front end |
| `th_pron.json` | 2,685 corrected word pronunciations, used before the FastThaiG2P dictionary |
| `th_en.json` | 618 common English words, brands and letter names as they are said in Thai |

**ONNX interface.** `input_ids` [1, T] int64, with a 0 at both ends and at most 512 tokens; `style` [1, 256] float32; `speed` [1] float32, equal to `pace` times the user's speed. The outputs are `waveform` [S] and `durations` [T] in 25 ms frames. Set `session.disable_quant_qdq=1` to unpack the weights once at load. Thai letters are not a valid input: text must go through the bundled front end.

## Training

| Data | Amount | Source and license |
|---|---|---|
| Synthetic Thai speech | 45.75 h, 15,591 clips | Generated with MOSS-TTS v1.5 (Apache-2.0) in four designed voices |
| Text | | Common Voice sentence collector (CC0), plus number, date and price templates of our own |

- **Voices.** All four were designed from text descriptions with [MOSS-VoiceGenerator](https://huggingface.co/OpenMOSS-Team/MOSS-VoiceGenerator). No real person was recorded or cloned.
- **Filtering.** Clips were kept only if Whisper large-v3-turbo transcribed them with a CER of 0.05 or less.
- **Steps.** 56,000 in total. The last 4,000 or so used only the 8.6 hours that Whisper-medium also transcribed almost without errors. In our tests that did not change the score measurably.
- **Thai input.** Numbers, clock times, phone numbers, units, common abbreviations and ๆ are written out first. Text then becomes phonemes and tones with FastThaiG2P (PyThaiTTS) and a list of corrected words. The phoneme timing comes from an aligner trained on these clips only.

## Limitations

- English words inside Thai text are read with a Thai accent. 618 common words and brands come from a list; other words are guessed from their spelling and can be wrong. The model was not trained on English.
- Less common abbreviations with dots are read letter by letter. Write them out in words.
- Tongue twisters and rows of similar syllables, such as ไม้ใหม่ไม่ไหม้, are often unclear.
- kawin has a weaker rising tone than the other voices.

## Responsible use

Tell listeners that the speech is machine generated, and do not use it to impersonate people or to deceive.

## License and credits

The model, voices and tables are under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE) for the models it builds on. The three Python files are CC0 1.0. Thanks to hexgrad (Kokoro), Yinghao Aaron Li and co-authors (StyleTTS 2), the OpenMOSS team, PyThaiNLP, and Mozilla Common Voice contributors.
