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

## 1b. Hugging Face Space: `thasaladev/rangsiman-tts-demo` (demo page)

Do this after step 1; the Space downloads the model from `thasaladev/rangsiman-tts`. The folder to upload is `space/` (`app.py`, `requirements.txt`, `README.md`).

```bash
hf repos create thasaladev/rangsiman-tts-demo --repo-type space --space-sdk gradio
hf upload thasaladev/rangsiman-tts-demo space . --repo-type space --exclude "__pycache__/*"
```

The first build takes a few minutes. The demo then appears at https://huggingface.co/spaces/thasaladev/rangsiman-tts-demo and in the Demo section of the GitHub Pages site. To test locally first:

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
- [ ] Try the demo Space once it has built.
- [ ] Read through the model card in `export/rangsiman-tts/README.md`.
- [ ] Confirm the license text and attributions to NECTEC, CMKL and Supertone.
