# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Thai developers who build apps and products and need a Thai voice they can run on-device (CPU, ONNX Runtime, Python), without a cloud API. They arrive at the project page to judge, quickly, whether the voice is good enough and how to use it.

Secondary audiences (not the priority): ML researchers checking the method and numbers, and Thai-speaking visitors who just want to hear it.

## Product Purpose

Rangsiman TTS is a Thai fine-tune of Supertone's Supertonic-3, an on-device ONNX text-to-speech model. It speaks Thai in 10 named voices, keeps Supertonic-3's other languages, is about 100 MB as int8, and runs faster than real time on a laptop CPU. The project page (GitHub Pages, `docs/`) exists to let a developer hear it, trust it, and start using it. Success: the visitor tries the in-browser demo and then goes to the model or the install snippet.

## Positioning

Thai goes in as phonemes with tones: a bundled G2P (PyThaiTTS FastThaiG2P) turns Thai text into 50 phoneme and tone units that the model reads, so the voice follows Thai tones instead of guessing from letters. It stays the stock Supertonic-3 graph and runtime, small enough to run in a browser tab (the demo runs entirely client-side: ONNX Runtime Web + Pyodide).

## Operating Context

- Primary action on the page: try the in-browser demo (type Thai, pick a voice, press Speak). The first load downloads ~150 MB, then it is cached.
- Next actions: open the model on Hugging Face (`thasaladev/rangsiman-tts`), copy the install / Python snippet, read the code on GitHub (`thasala-dev/rangsiman-tts`).
- Static site with no build step: `docs/index.html`, `docs/assets/css/styles.css`, `docs/assets/js/main.js`, `docs/assets/js/demo.js`, `docs/demo/` (worker + Pyodide G2P), `docs/coi-sw.js`, data in `docs/assets/data/site.json` (written by `tools/build_site.py`).

## Capabilities and Constraints

- 10 voices: mali, fah, dao, pim, nam (female); tawan, khun, krit, nont, chai (male). Thai names: มะลิ ฟ้า ดาว พิม น้ำ ตะวัน คุณ กฤต นนท์ ชัย.
- `lang="th"` through `rangsiman_tts.RangsimanTTS`; Thai speed 1.0.
- Weights (v2.0-preview) are OpenRAIL-M: commercial use allowed, use restrictions apply; code is CC0. v1.0 and v1.1 are retired and non-commercial. The page must keep the use-restriction and no-impersonation notice next to the demo.
- No native-listener tone rating yet; CER measures intelligibility, not naturalness. Do not claim naturalness scores.
- v2.0-preview is less accurate than the retired v1.1 (CER 0.119 vs 0.091, the 69 test sentences not in its training data); say so next to the results.

## Brand Commitments

- Name: "Rangsiman TTS" (รังสิมันต์ = rays of light), exact spelling.
- Bilingual Thai / English throughout.
- Orange sun colour is the brand colour.
- Everything else visual may change.

## Evidence on Hand

- Measured results in `docs/assets/data/site.json`: CER by voice (int8 runtime), model comparison (Supertonic-3, letter input, MakHam reference, Rangsiman), size and speed.
- Mean int8 CER 0.075 at speed 1.0; tone test 0.57 (vs 0.38 letter input); English CER 0.00; ~102 MB int8.
- Browser demo measured faster than real time on a laptop (5.9 s audio in ~3 s).
- No testimonials, users, press, or listener studies exist. Do not invent any.

## Product Principles

1. Let them hear it first: the demo is the proof.
2. Numbers are measured and labelled with how they were measured.
3. Honest limits sit next to the claims (preview accuracy, tones not yet listener-rated).
4. Thai first, English alongside.
