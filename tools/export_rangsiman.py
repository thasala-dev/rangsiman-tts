"""Export a trained checkpoint as the "Rangsiman TTS" ONNX model folder.

Instead of re-tracing the onnx2torch graphs, every tensor that changed during training is
written back into Supertonic-3's ORIGINAL ONNX files (matched to its initializer by the
content hash of its original value). Graph, I/O names, the baked-in CFG + Euler step and the
vocoder stay exactly as in Supertonic-3, so the stock `supertonic` runtime loads the result.

    python tools/export_rangsiman.py --state runs/stage_c/stage_b_01000.pt --out export/rangsiman-tts
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import torch  # noqa: E402
from onnx import numpy_helper  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from eval_voices import load_model  # noqa: E402
from train_stage_a import MODEL_DIR, Model  # noqa: E402

NAME = "Rangsiman TTS"


def _h(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return hashlib.md5(a.tobytes()).hexdigest() + str(a.shape)


def patch(onnx_in, onnx_out, orig_mod, new_mod):
    m = onnx.load(onnx_in)
    by_hash = {}
    for init in m.graph.initializer:
        a = numpy_helper.to_array(init)
        if a.dtype == np.float32 and a.size > 16:
            by_hash.setdefault(_h(a), []).append(init)
    o_sd, n_sd = orig_mod.state_dict(), new_mod.state_dict()
    changed = written = 0
    unmatched = []
    for k, new in n_sd.items():
        old = o_sd.get(k)
        if old is None or not new.is_floating_point() or torch.equal(old.cpu(), new.cpu()):
            continue
        changed += 1
        inits = by_hash.get(_h(old.cpu().numpy()))
        if not inits:
            unmatched.append(k)
            continue
        arr = new.detach().cpu().numpy().astype(np.float32)
        for init in inits:
            init.CopyFrom(numpy_helper.from_array(arr, init.name))
            written += 1
    m.doc_string = f"{NAME} (Thai fine-tune of Supertone/supertonic-3)"
    meta = {p.key: p for p in m.metadata_props}
    for key, val in (("model_name", NAME), ("base_model", "Supertone/supertonic-3")):
        if key in meta:
            meta[key].value = val
        else:
            m.metadata_props.add(key=key, value=val)
    onnx.save(m, onnx_out)
    return changed, written, unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "export/rangsiman-tts"))
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints/s3_torch"))
    ap.add_argument("--eval-md", default=None, help="markdown file with evaluation results for the model card")
    ap.add_argument("--card", default=os.path.join(ROOT, "MODEL_CARD.md"), help="model card template")
    ap.add_argument("--commercial", action="store_true",
                    help="commercial-use edition: only the ten preset voices. Leaves out TH1/TH2 (corpus styles) and "
                         "fahsai/tawannoi (learned on v1.1, which was trained on non-commercial TSync2)")
    a = ap.parse_args()

    new, state = load_model(a.state, a.ckpt, "cpu")
    orig = Model(a.ckpt, "cpu", "F1")
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    shutil.copytree(MODEL_DIR, a.out, ignore=shutil.ignore_patterns("img", ".git*", ".cache"))
    for f, om, nm in (("text_encoder", orig.te, new.te), ("duration_predictor", orig.dp, new.dp),
                      ("vector_estimator", orig.vf, new.vf)):
        p = f"{a.out}/onnx/{f}.onnx"
        changed, written, unmatched = patch(p, p, om, nm)
        print(f"{f:20s} changed tensors={changed} written initializers={written} unmatched={len(unmatched)}")
        assert not unmatched, unmatched[:5]

    # trained corpus voices next to the original presets (F1-F5, M1-M5 are unchanged)
    def voice(ttl, dp):
        return {"style_ttl": {"data": ttl.numpy().tolist(), "dims": list(ttl.shape), "type": "float32"},
                "style_dp": {"data": dp.numpy().tolist(), "dims": list(dp.shape), "type": "float32"}}
    if not a.commercial:
        json.dump(voice(state["style_ttl"], state["style_dp"]), open(f"{a.out}/voice_styles/TH1.json", "w"))
    if not a.commercial and "x_style_ttl" in state:
        json.dump(voice(state["x_style_ttl"], state["x_style_dp"]), open(f"{a.out}/voice_styles/TH2.json", "w"))
    # named voices: voice_styles/<name>.json next to Supertonic-3's F1..M5 (identical vectors)
    sys.path.insert(0, ROOT)
    from rangsiman_tts import VOICES
    voices = [v for v in VOICES if v[2]]  # fahsai/tawannoi have no Supertonic-3 id; they are added by hand (v1.1)
    for name, _, sid, _ in voices:
        shutil.copy(f"{a.out}/voice_styles/{sid}.json", f"{a.out}/voice_styles/{name}.json")
    phon = bool(state.get("phoneme_rows"))
    if phon:  # stage D: Thai is fed as G2P phoneme carriers, ship the front-end next to the model
        for f in ("rangsiman_tts.py", "rangsiman_g2p.py", "rangsiman_phonemes.json", "thai_frontend.py"):
            shutil.copy(os.path.join(ROOT, f), f"{a.out}/{f}")
        if a.commercial:  # the shipped runtime must not list voices that are not in the package
            p = f"{a.out}/rangsiman_tts.py"
            src = open(p, encoding="utf-8").read().splitlines(keepends=True)
            open(p, "w", encoding="utf-8").writelines(
                ln for ln in src if not ln.startswith(('    ("fahsai"', '    ("tawannoi"')))
    json.dump({"name": NAME, "base_model": "Supertone/supertonic-3", "checkpoint": os.path.relpath(a.state, ROOT),
               "thai_lang_tag": "na", "recommended": ({"lang": "th", "speed": 1.0,
                                "note": "lang='th' via rangsiman_tts.RangsimanTTS; with plain supertonic.TTS use "
                                        "rangsiman_g2p.thai_to_phonemes(text) and lang='na'"}
                               if phon else {"lang": "na", "speed": 1.0}),
               "thai_input": ("use rangsiman_tts.RangsimanTTS(...).synthesize(text, ..., lang='th'), or pass "
                              "rangsiman_g2p.thai_to_phonemes(text) with lang='na' (needs pythainlp + pythaitts)")
               if phon else "thai letters",
               "voices": {**{name: {"thai": th, "supertonic3_id": sid, "gender": g} for name, th, sid, g in voices},
                          **({} if a.commercial else {"TH1": "TSync2 corpus voice (non-commercial data)",
                                                      "TH2": "Porjai corpus average voice"})}},
              open(f"{a.out}/rangsiman.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"model_name": NAME, "model_type": "onnx", "base_model": "Supertone/supertonic-3",
               "description": "Stub config for Hugging Face. The actual model is located at onnx/ "
                              "(load with supertonic.TTS(model_dir=...))."},
              open(f"{a.out}/config.json", "w"), indent=2)
    # model card replaces Supertonic-3's README; LICENSE (OpenRAIL-M) is kept as-is
    card = open(a.card, encoding="utf-8").read()
    ev = open(a.eval_md, encoding="utf-8").read().strip() if a.eval_md else "(pending)"
    open(f"{a.out}/README.md", "w", encoding="utf-8").write(card.replace("{{EVAL}}", ev))
    shutil.copy(os.path.join(MODEL_DIR, "README.md"), f"{a.out}/SUPERTONIC3_README.md")
    print("exported to", a.out)


if __name__ == "__main__":
    main()
