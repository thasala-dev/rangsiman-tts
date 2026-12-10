"""Rangsiman TTS: the stock `supertonic` runtime plus `lang="th"`.

    import sys; sys.path.insert(0, model_dir)
    from rangsiman_tts import RangsimanTTS
    tts = RangsimanTTS(model_dir=model_dir)
    wav, dur = tts.synthesize("สวัสดีครับ ราคา 1,250 บาท", voice_style=tts.get_voice_style("fah"), lang="th")

Voices: mali มะลิ, fah ฟ้า, dao ดาว, pim พิม, nam น้ำ (female); tawan ตะวัน, khun คุณ, krit กฤต,
nont นนท์, chai ชัย (male). get_voice_style() also takes the Thai name or the Supertonic-3 ID (F1..M5).

With lang="th" the text is normalized (numbers, abbreviations), split into phrases, converted to
phoneme and tone symbols by rangsiman_g2p, and synthesized with the model's Thai settings
(internal tag "na", speed 1.0 unless given). Every other lang is passed to supertonic unchanged.
License: CC0 1.0.
"""

import os
import re
import sys

import numpy as np
from supertonic import TTS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rangsiman_g2p import thai_to_phonemes  # noqa: E402

THAI_SPEED = 1.0

# Voice names. Each name is also a file in voice_styles/ (e.g. voice_styles/mali.json), so plain
# supertonic.TTS.get_voice_style("mali") works too. Supertonic-3's IDs (F1..M5) remain as aliases.
VOICES = [  # (name, Thai, Supertonic-3 id, gender)
    ("mali", "มะลิ", "F1", "F"), ("fah", "ฟ้า", "F2", "F"), ("dao", "ดาว", "F3", "F"),
    ("pim", "พิม", "F4", "F"), ("nam", "น้ำ", "F5", "F"),
    ("tawan", "ตะวัน", "M1", "M"), ("khun", "คุณ", "M2", "M"), ("krit", "กฤต", "M3", "M"),
    ("nont", "นนท์", "M4", "M"), ("chai", "ชัย", "M5", "M"),
    ("fahsai", "ฟ้าใส", None, "F"),  # younger fah, made from fah's own voice (no Supertonic-3 id)
    ("tawannoi", "ตะวันน้อย", None, "M"),  # younger tawan, made from tawan's own voice
]
VOICE_ALIASES = {th: name for name, th, _, _ in VOICES}
VOICE_ALIASES.update({sid: name for name, _, sid, _ in VOICES if sid})
_BREAK = re.compile(r"[\n.!?。…]+|[,;:]\s+|\s{2,}|ฯลฯ")


def thai_phrases(text, max_chars=120):
    """Split Thai text at punctuation, then at spaces, into phrases of at most max_chars."""
    out = []
    for part in _BREAK.split(text):
        part = part.strip()
        if not part:
            continue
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


def voice_file_name(voice):
    """'มะลิ', 'MALI', 'mali' or 'F1' -> 'mali'. Unknown names (TH1, TH2, custom files) pass through."""
    v = voice.strip()
    return VOICE_ALIASES.get(v) or VOICE_ALIASES.get(v.upper()) or (v.lower() if v.lower() in
                                                                      {n for n, *_ in VOICES} else v)


class RangsimanTTS(TTS):
    def __init__(self, model_dir=None, auto_download=False, **kw):
        super().__init__(model_dir=model_dir, auto_download=auto_download, **kw)

    def get_voice_style(self, voice_name):
        """Accepts mali / มะลิ / F1 (and any other file in voice_styles/)."""
        return super().get_voice_style(voice_file_name(voice_name))

    def synthesize(self, text, voice_style, total_steps=8, speed=None, max_chunk_length=None,
                   silence_duration=0.3, lang=None, verbose=False):
        if lang not in ("th", "tha", "thai"):
            kw = {} if speed is None else {"speed": speed}
            return super().synthesize(text, voice_style, total_steps=total_steps, max_chunk_length=max_chunk_length,
                                      silence_duration=silence_duration, lang=lang, verbose=verbose, **kw)
        speed = THAI_SPEED if speed is None else speed
        wavs, total = [], 0.0
        sr = self.sample_rate if hasattr(self, "sample_rate") else 44100
        gap = np.zeros(int(silence_duration * sr), np.float32)
        for i, phrase in enumerate(thai_phrases(text)):
            ph = thai_to_phonemes(phrase)
            if not ph.strip():
                continue
            w, d = super().synthesize(ph, voice_style, total_steps=total_steps, speed=speed,
                                      max_chunk_length=10_000, silence_duration=silence_duration,
                                      lang="na", verbose=verbose)
            w = np.asarray(w, np.float32).reshape(-1)
            if wavs:
                wavs.append(gap)
                total += silence_duration
            wavs.append(w)
            total += float(np.asarray(d).reshape(-1).sum())
        wav = np.concatenate(wavs) if wavs else np.zeros(0, np.float32)
        return wav[None, :], np.array([total], np.float32)
