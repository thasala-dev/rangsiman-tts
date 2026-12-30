"""Rangsiman TTS 3: Thai text to speech with ONNX Runtime.

    from rangsiman_tts import RangsimanTTS          # with the model folder on sys.path
    tts = RangsimanTTS()                            # the folder this file is in
    wav, sr = tts.synthesize("สวัสดีครับ ราคา 1,250 บาท", voice="mint")
    tts.save("out.wav", wav)

    python rangsiman_tts.py "สวัสดีครับ" --voice korn --out out.wav

Voices: kanya กัญญา, mint มินต์ (female); kawin กวิน, korn กร (male).
Needs onnxruntime, numpy, pythainlp and pythaitts (Thai grapheme to phoneme). Code: CC0 1.0. Model: Apache-2.0.
"""

import json
import os
import re
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rangsiman_g2p import TONES, VOWELS, g2p, ipa_units  # noqa: E402
from th_fix import Fix, read  # noqa: E402

_VOW, _TONE = {v for v, _ in VOWELS}, {t for t, _ in TONES}
_BREAK = re.compile(r"[,;:]\s+|\s{2,}(?![\sๆ])|[。…]+")
_FIX = None
MAX_TOKENS = 400  # the text encoder takes 512 positions


def thai_phrases(text, max_chars=150):
    """Text as it is spoken (numbers, times, abbreviations written out), split at punctuation, then at spaces,
    into phrases of at most max_chars where the text has spaces."""
    out = []
    # full stops are looked at after read(): the dots of พ.ศ. and 3.5 are not ends of sentences
    for part in (p for line in text.splitlines() for c in _BREAK.split(line) for p in re.split(r"[.!?]+", read(c))):
        cur = ""
        for w in part.split():
            if cur and len(cur) + 1 + len(w) > max_chars:
                out.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}" if cur else w
        if cur:
            out.append(cur)
    return out


class RangsimanTTS:
    def __init__(self, model_dir=HERE, threads=None, low_memory=False):
        """threads: CPU threads (default: ONNX Runtime's choice). low_memory: about 200 MB less RAM, slightly slower."""
        import onnxruntime as ort
        read = lambda f: json.load(open(os.path.join(model_dir, f), encoding="utf-8"))  # noqa: E731
        self.config, self.vocab, voices = read("config.json"), read("tokens.json"), read("voices.json")
        self.sample_rate = self.config["sample_rate"]
        self.voices = {v: np.array(x["style"], np.float32)[None] for v, x in voices.items()}
        self._alias = {x["thai"]: v for v, x in voices.items()}
        o = ort.SessionOptions()
        if threads:
            o.intra_op_num_threads = threads
        if not low_memory:  # turn the int8 weights back into float once, at load
            o.add_session_config_entry("session.disable_quant_qdq", "1")
        self.session = ort.InferenceSession(os.path.join(model_dir, "onnx", "model.onnx"), o, providers=["CPUExecutionProvider"])

    def tokens(self, text, raw=True):
        """Thai text -> list of words, each a list of token ids. Spaces and , . ! ? are one-token pauses.
        raw=False: the text has been through read() already, as the output of thai_phrases has."""
        global _FIX
        if _FIX is None:
            _FIX = Fix(g2p())
        V, out = self.vocab, []
        pause = {V[p] for p in " ,.!?"}
        for part in re.findall(r"[^\s,.!?]+|[\s,.!?]+", read(text) if raw else text):
            if re.match(r"[\s,.!?]", part):
                p = next((c for c in part if c in "?!.,"), " ")
                if out and out[-1][0] not in pause:
                    out.append([V[p]])
                elif out and p != " ":
                    out[-1] = [V[p]]
                continue
            for units in (u for w in _FIX.segment(part) for u in ipa_units(_FIX.pron(w))):
                w, last = [], None
                for u in units:  # a tone belongs to the vowel before it
                    if u in _TONE:
                        if last is not None:
                            w[last] += u
                            last = None
                    else:
                        if u in _VOW:
                            last = len(w)
                        w.append(u)
                w = [u + "˧" if u in _VOW else u for u in w]
                if any(u[0] in "aiueoɛɔɯɤ" for u in w):
                    out.append([V[u] for u in w])
        while out and out[-1] == [V[" "]]:
            out.pop()
        return out

    def voice(self, name):
        n = self._alias.get(name.strip(), name.strip().lower())
        if n not in self.voices:
            raise ValueError(f"unknown voice {name!r}; choose from {', '.join(self.voices)}")
        return self.voices[n]

    def _run(self, ids, style, speed):
        feed = dict(input_ids=np.array([[0, *ids, 0]], np.int64), style=style,
                    speed=np.array([speed * self.config["pace"]], np.float32))
        return self.session.run(["waveform"], feed)[0]

    def synthesize(self, text, voice="mint", speed=1.0, silence=0.2):
        """-> (float32 mono samples, sample rate). silence: seconds between phrases."""
        if not 0.5 <= speed <= 2:
            raise ValueError("speed must be between 0.5 and 2")
        style, parts = self.voice(voice), []
        for phrase in thai_phrases(text):
            ids = []
            for w in self.tokens(phrase, raw=False):
                if len(ids) + len(w) > MAX_TOKENS:  # a very long phrase without spaces
                    parts.append(self._run(ids, style, speed))
                    ids = []
                ids += w
            if ids:
                parts.append(self._run(ids, style, speed))
        gap = np.zeros(int(silence * self.sample_rate), np.float32)
        wav = [x for p in parts for x in (gap, p)][1:]
        return (np.concatenate(wav) if wav else np.zeros(0, np.float32)), self.sample_rate

    def save(self, path, wav):
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(self.sample_rate)
            f.writeframes((np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Thai text to speech")
    ap.add_argument("text")
    ap.add_argument("--voice", default="mint")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--out", default="out.wav")
    a = ap.parse_args()
    tts = RangsimanTTS()
    audio, rate = tts.synthesize(a.text, a.voice, a.speed)
    tts.save(a.out, audio)
    print(f"{a.out}: {len(audio) / rate:.1f} s")
