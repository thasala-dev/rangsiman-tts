"""Speak Thai text with Supertonic-3 via the Thai frontend.

    python speak_thai.py "สวัสดีครับ ยินดีที่ได้รู้จัก" -o out.wav
    python speak_thai.py "..." --scheme en --voice F1 --show
"""

import argparse
import warnings

warnings.filterwarnings("ignore")

from supertonic import TTS  # noqa: E402

from thai_frontend import thai_to_supertonic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("-o", "--out", default="thai.wav")
    ap.add_argument("--scheme", default="vi", choices=["vi", "en", "id", "royin"],
                    help="vi = Vietnamese spelling with tones (best in our tests)")
    ap.add_argument("--voice", default="F1", help="M1-M5, F1-F5")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--show", action="store_true", help="print the converted text")
    a = ap.parse_args()

    text, lang = thai_to_supertonic(a.text, a.scheme)
    if a.show:
        print(f"[{lang}] {text}")
    tts = TTS()
    wav, _ = tts.synthesize(text, voice_style=tts.get_voice_style(a.voice), lang=lang,
                            speed=a.speed)
    tts.save_audio(wav, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
