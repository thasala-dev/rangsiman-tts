"""Does the browser (docs/demo/worker3.js) give the same token ids as rangsiman_tts.py?

    python tools/check_web_v3.py ref <release folder> texts.json ref.json    # Python with pythaitts and onnxruntime
    node tools/check_web_v3.mjs texts.json ref.json <tokens.json>

texts.json: a list of strings. The order matters: the tltk fallback keeps statistics that change as it runs.
"""
import json
import sys

if __name__ == "__main__":
    _, _, rel, texts, out = sys.argv
    sys.path.insert(0, rel)
    from rangsiman_tts import RangsimanTTS, thai_phrases
    t = RangsimanTTS.__new__(RangsimanTTS)  # the text side only
    t.vocab = json.load(open(rel + "/tokens.json", encoding="utf-8"))
    ref = [[[i for w in t.tokens(p, raw=False) for i in w] for p in thai_phrases(s)] for s in json.load(open(texts, encoding="utf-8"))]
    json.dump([[p for p in r if p] for r in ref], open(out, "w"))
