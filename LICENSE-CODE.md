# License: code

The source code in this repository that was written for Rangsiman TTS (`tools/`, `docs/demo/`, `kokoro_th/*.py`, the Python files in `release_v3/`, `thai_frontend.py`, `speak_thai.py`) is dedicated to the public domain under **CC0 1.0 Universal**.

https://creativecommons.org/publicdomain/zero/1.0/legalcode

This dedication covers **only the code**. It does **not** cover:

- **`kokoro_th/kokoro/`:** model code from [hexgrad/kokoro](https://github.com/hexgrad/kokoro), Apache-2.0; see the `LICENSE` file in that folder.
- **v3.0 model and voices:** Apache-2.0, see `release_v3/LICENSE` and `release_v3/NOTICE`.
- **v1 and v2 model weights in `export/rangsiman-tts/`:** these are a derivative of Supertone/supertonic-3, released under BigScience OpenRAIL-M. See that folder's `LICENSE` and `README.md`.
- **Training data:**
  - TSync2 (NECTEC), CC BY-NC-SA 3.0
  - Porjai (CMKL), CC BY-SA 4.0
- **Third-party code and models used by these tools**, which keep their own licenses:
  - supertonic
  - open-supertonic-tts / speech-encoder
  - onnx2torch
  - faster-whisper
  - pythainlp
  - tltk
