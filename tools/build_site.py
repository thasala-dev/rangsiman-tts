"""Generate the GitHub Pages samples + data (docs/assets/{audio,data}) from an exported model.

    python tools/build_site.py --model export/rangsiman-tts-int8 --cer runs/stage_c/sel20_XXXXX/voices.json \
        --progress progress.json --size size.json

Audio: every test sentence x every preset voice (seed 0, first take), plus before/after clips
with the original Supertonic-3. Encoded as 64 kb/s MP3 to keep the repo small.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from supertonic import TTS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thai_frontend import normalize_thai  # noqa: E402

VOICES = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]
sys.path.insert(0, ROOT)
from rangsiman_tts import VOICES as NAMED  # noqa: E402
NAMES = {sid: dict(name=n, th=th) for n, th, sid, _ in NAMED}
COMPARE = [(0, "F1"), (4, "M1"), (13, "F2")]


def mp3(wav, path, sr=44100):
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, np.asarray(wav).squeeze(), sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f.name, "-b:a", "64k", path], check=True)


def say(tts, text, voice, phonemes=False):
    np.random.seed(0)
    t = normalize_thai(text)
    if phonemes:
        from rangsiman_g2p import thai_to_phonemes
        t = thai_to_phonemes(t, normalize=False)
    wav, _ = tts.synthesize(t, voice_style=tts.get_voice_style(voice), lang="na", speed=1.0)
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cer", required=True, help="voices.json from eval_voices.py (20 sentences)")
    ap.add_argument("--progress", required=True, help='[{"name","cer","best"?}]')
    ap.add_argument("--size", required=True, help='[{"name","size","time","best"?}]')
    ap.add_argument("--out", default=os.path.join(ROOT, "docs"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--voices", nargs="+", default=VOICES)
    ap.add_argument("--makham", default=os.path.join(ROOT, "runs/final/makham"),
                    help="MakHam TTS wavs from tools/gen_makham.py (newvoice_{female,male}_NN.wav)")
    ap.add_argument("--phonemes", action="store_true", help="model takes rangsiman_g2p phoneme input (stage D)")
    a = ap.parse_args()

    sents = [l.strip() for l in open(os.path.join(ROOT, "thai_test/sentences.txt"), encoding="utf-8") if l.strip()][:a.n]
    adir = f"{a.out}/assets/audio"
    os.makedirs(adir, exist_ok=True)
    os.makedirs(f"{a.out}/assets/data", exist_ok=True)

    tts = TTS(model_dir=a.model, auto_download=False)
    clips = {}
    for v in a.voices:
        clips[v] = {}
        for i, s in enumerate(sents):
            rel = f"assets/audio/{v}_{i + 1:02d}.mp3"
            mp3(say(tts, s, v, a.phonemes), f"{a.out}/{rel}")
            clips[v][f"s{i + 1:02d}"] = rel
        print(v, "done", flush=True)

    orig = TTS(model_dir=os.path.expanduser("~/.cache/supertonic3"), auto_download=False)
    compare = []
    for i, v in COMPARE:
        if i >= len(sents):
            continue
        o = f"assets/audio/orig_{v}_{i + 1:02d}.mp3"
        mp3(say(orig, sents[i], v), f"{a.out}/{o}")
        row = dict(text=sents[i], voice=v, original=o,
                   rangsiman=clips[v][f"s{i + 1:02d}"] if v in clips else _one(tts, sents[i], v, a.out, i, a.phonemes))
        spk = "newvoice_female" if v.startswith("F") else "newvoice_male"
        mk = f"{a.makham}/{spk}_{i + 1:02d}.wav"
        if os.path.exists(mk):
            rel = f"assets/audio/makham_{spk.split('_')[1]}_{i + 1:02d}.mp3"
            mp3(sf.read(mk)[0], f"{a.out}/{rel}", sr=sf.info(mk).samplerate)
            row["makham"] = rel
        compare.append(row)

    cer = json.load(open(a.cer))
    site = dict(
        voices=[dict(id=v, gender=v[0], **NAMES.get(v, {})) for v in a.voices],
        sentences=[dict(id=f"s{i + 1:02d}", text=s) for i, s in enumerate(sents)],
        clips=clips, compare=compare,
        cer_by_voice={v: cer[v] for v in a.voices if v in cer},
        progress=json.load(open(a.progress)), size=json.load(open(a.size)))
    json.dump(site, open(f"{a.out}/assets/data/site.json", "w"), ensure_ascii=False, indent=1)
    mb = sum(os.path.getsize(f"{adir}/{f}") for f in os.listdir(adir)) / 1e6
    print(f"site data written, audio {mb:.1f} MB")


def _one(tts, text, v, out, i, phonemes=False):
    rel = f"assets/audio/{v}_{i + 1:02d}.mp3"
    mp3(say(tts, text, v, phonemes), f"{out}/{rel}")
    return rel


if __name__ == "__main__":
    main()
