# Publishing checklist: Rangsiman TTS

Run these yourself. Nothing is uploaded automatically.

## 1. Hugging Face: `thasaladev/rangsiman-tts` (model weights, OpenRAIL-M, non-commercial)

The folder to upload is `export/rangsiman-tts/`, about 102 MB. It contains:
- `onnx/`, int8
- `voice_styles/`
- `README.md` (the model card)
- `LICENSE`
- `rangsiman.json`
- `config.json`
- `rangsiman_tts.py`, `rangsiman_g2p.py`, `rangsiman_phonemes.json`, `thai_frontend.py` (the Thai front-end; `RangsimanTTS` adds `lang="th"`)

```bash
pip install -U huggingface_hub
hf auth login
hf repos create thasaladev/rangsiman-tts --repo-type model
hf upload thasaladev/rangsiman-tts export/rangsiman-tts . --repo-type model --exclude "__pycache__/*" --commit-message "Rangsiman TTS v1.0"
```

Check the upload:

```bash
pip install supertonic huggingface_hub pythainlp pythaitts
python -c "import sys; from huggingface_hub import snapshot_download; d=snapshot_download('thasaladev/rangsiman-tts'); sys.path.insert(0,d); from rangsiman_tts import RangsimanTTS; t=RangsimanTTS(model_dir=d); w,_=t.synthesize('สวัสดีครับ', voice_style=t.get_voice_style('fah'), lang='th'); t.save_audio(w,'check.wav')"
```

## 1b. In-browser demo (Demo section of the project page)

The demo runs entirely in the visitor's browser: ONNX Runtime Web for the model and Pyodide for the Thai G2P (`docs/demo/`). It loads the model from `thasaladev/rangsiman-tts` (`main`), so build and upload the browser copy of the vector estimator with the model:

```bash
python tools/build_web_demo.py --fp32 export/rangsiman-tts-fp32 --release export/rangsiman-tts
hf upload thasaladev/rangsiman-tts export/rangsiman-tts . --repo-type model --exclude "__pycache__/*"
```

When the model files on the Hub change (e.g. v1.1), bump `MODEL_VERSION` in `docs/demo/worker.js` so returning visitors download the new files instead of their cached copy.

`space/` is a Gradio version of the same demo. Hugging Face now requires a paid plan (PRO, or Team for organizations) to run Gradio Spaces, so it is not published; it still works locally:

```bash
cd space && RANGSIMAN_MODEL_DIR=../export/rangsiman-tts python app.py
```

## 2. GitHub: `thasala-dev/rangsiman-tts` (code, CC0, and the project page)

`.gitignore` already excludes data, runs, checkpoints, export and `*.onnx`/`*.pt`/`*.npy`.

```bash
git init -b main
git add .
git status   # check that no data/, runs/, export/ or large files are listed
git commit -m "Rangsiman TTS: code, docs and project page"
git remote add origin https://github.com/thasala-dev/rangsiman-tts.git
git push -u origin main
```

## 3. GitHub Pages

1. On GitHub, open **Settings → Pages**.
2. Under **Source**, choose "Deploy from a branch".
3. Set the branch to `main` and the folder to `/docs`.

The page will appear at https://thasala-dev.github.io/rangsiman-tts. The audio samples are in `docs/assets/audio/`, about 64 kb/s MP3.

## Before publishing

- [ ] Listen to the samples on the page, and have a native Thai speaker check the tones.
- [ ] Try the Demo section of the project page (first load downloads ~150 MB, then it is cached).
- [ ] Read through the model card in `export/rangsiman-tts/README.md`.
- [ ] Confirm the license text and attributions to NECTEC, CMKL and Supertone.
