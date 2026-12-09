"""Browser (Pyodide) side of the Rangsiman TTS demo: Thai text -> list of phoneme carrier strings,
one per phrase, exactly as rangsiman_tts.RangsimanTTS does in Python."""
import sys
import types

# pythaitts imports these at package load for its own TTS models; the G2P does not need them.
for _m in ("onnxruntime", "huggingface_hub", "soundfile"):
    if _m not in sys.modules:
        _stub = types.ModuleType(_m)
        _stub.hf_hub_download = None
        sys.modules[_m] = _stub

import re  # noqa: E402

from rangsiman_g2p import thai_to_phonemes  # noqa: E402

_BREAK = re.compile(r"[\n.!?。…]+|[,;:]\s+|\s{2,}|ฯลฯ")


def thai_phrases(text, max_chars=120):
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


def phonemes(text):
    out = []
    for p in thai_phrases(text):
        ph = thai_to_phonemes(p)
        if ph.strip():
            out.append(ph)
    return out


def warm_up():
    return phonemes("สวัสดี")
