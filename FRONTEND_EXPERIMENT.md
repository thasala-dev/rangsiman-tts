# Rangsiman TTS: Thai on Supertonic-3 (no training)

Supertonic-3 does not support Thai: fed Thai script, it produces gibberish
(Whisper CER around 0.88). `thai_frontend.py` converts Thai text into Latin-script
respellings the model can read:

1. Normalize the text: Thai digits, numbers to words, ๆ, ฯลฯ, %, ฿
2. Tokenize with pythainlp, then run tltk G2P to get syllables with tones
3. Respell each syllable in the chosen scheme (`vi` maps Thai tones to Vietnamese tone marks)

## Usage

```bash
python speak_thai.py "สวัสดีครับ ยินดีที่ได้รู้จัก" -o out.wav --show
```

```python
from thai_frontend import thai_to_supertonic
text, lang = thai_to_supertonic("สวัสดีครับ", scheme="vi")   # -> ("Xạ oặt đi khrắp", "vi")
```

Dependencies: `pip install supertonic pythainlp tltk pandas requests scikit-learn`
(tltk pins scikit-learn~=1.2, but 1.6.1 works with numpy 2 on Python 3.9).

## Results (20 sentences, Whisper-medium forced-Thai CER, lower is better)

| Variant | Run 1 | Run 2 (after frontend fixes) |
|---|---|---|
| Thai script, `lang=na` | 0.88 | — |
| RTGS (royin), `na` | 0.53 | — |
| English respelling, `na` | 0.41 | 0.44 |
| English respelling, `en` | 0.44 | 0.41 |
| Indonesian spelling, `id` | 0.49 | 0.45 |
| **Vietnamese spelling + tones, `vi`** | **0.36** | **0.39** |

Run-to-run noise is about ±0.03 on the means and up to ±0.1 on single sentences.
Run 1 used the frontend before the ๆ and segmentation fixes.

Tone test (F0 contours of คา ข่า ค่า ค้า ขา): the `en` scheme gives the same
contour for all five tones. The `vi` scheme gives distinct contours: high tone
rises (+5 st), low and falling tones fall to about −3 st, rising tone dips then
rises. The Thai falling tone is still too low at its start, because Vietnamese
has no high-falling tone.

Audio and per-sentence results are in `thai_test/eval/` (`results.json`, `results_run2.json`).

## Limits

- CER around 0.4 means the speech is understandable but clearly accented. This is a prototype, not production quality.
- G2P errors come from tltk on rare words, names and loanwords.
- Real Thai quality needs fine-tuning or training on Thai speech (see the earlier analysis).
