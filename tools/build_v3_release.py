"""Assemble export/rangsiman-tts-v3 (Rangsiman TTS 3.0-preview): runtime, int8 ONNX, voices, token table, licences.

    python tools/build_v3_release.py kokoro_th/runs/onnx
"""
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "kokoro_th")]
from th_text import IDS, N_TOKEN, PUNCT  # noqa: E402

VERSION = "3.0.2-preview"
VOICES = dict(kanya=("กัญญา", "female"), mint=("มินต์", "female"), kawin=("กวิน", "male"), korn=("กร", "male"))

src, out = sys.argv[1], os.path.join(ROOT, "export", "rangsiman-tts-v3")
os.makedirs(out + "/onnx", exist_ok=True)
shutil.copyfile(src + "/model_w8.onnx", out + "/onnx/model.onnx")
style = np.load(src + "/voices.npz")


def dump(name, x):
    json.dump(x, open(f"{out}/{name}", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":") if name == "voices.json" else None,
              indent=None if name == "voices.json" else 1)


dump("voices.json", {v: dict(thai=t, gender=g, style=[round(float(x), 6) for x in style[v][0]]) for v, (t, g) in VOICES.items()})
dump("tokens.json", PUNCT | IDS)
dump("config.json", dict(model_type="rangsiman-tts", version=VERSION, base_model="hexgrad/Kokoro-82M", sample_rate=24000, n_token=N_TOKEN,
                         pace=0.87))  # pace: the model speed that a user sees as 1.0
for f in ("rangsiman_g2p.py", "thai_frontend.py"):
    shutil.copyfile(f"{ROOT}/{f}", f"{out}/{f}")
for f in ("th_fix.py", "th_pron.json", "th_en.json"):
    shutil.copyfile(f"{ROOT}/kokoro_th/{f}", f"{out}/{f}")
for f in os.listdir(ROOT + "/release_v3"):
    if os.path.isfile(f"{ROOT}/release_v3/{f}"):
        shutil.copyfile(f"{ROOT}/release_v3/{f}", f"{out}/{f}")
os.makedirs(out + "/assets", exist_ok=True)
shutil.copyfile(ROOT + "/tools/site_art/out/banner-tts-v3.png", out + "/assets/banner.png")  # rendered from banner-tts-v3.html

# the samples of the model card, made with the files just written
sys.path.insert(0, out)
from rangsiman_tts import RangsimanTTS  # noqa: E402
SAMPLES = dict(kanya="ร้านกาแฟนี้เปิดตั้งแต่เจ็ดโมงเช้า", mint="สวัสดีค่ะ วันนี้อากาศดีมาก เราไปเที่ยวทะเลกันไหมคะ",
               kawin="กรุณารอสักครู่ เจ้าหน้าที่กำลังตรวจสอบข้อมูล", korn="ราคาสินค้าชิ้นนี้ 1,250 บาท จัดส่งฟรีทั่วประเทศครับ")
os.makedirs(out + "/samples", exist_ok=True)
tts = RangsimanTTS(model_dir=out)
for v, t in SAMPLES.items():
    if not os.path.exists(f"{out}/samples/{v}.wav"):
        tts.save(f"{out}/samples/{v}.wav", tts.synthesize(t, v)[0])

total = 0
for d, _, fs in os.walk(out):
    if "__pycache__" not in d:
        for f in sorted(fs):
            n = os.path.getsize(f"{d}/{f}")
            total += n
            print(f"{n / 1e6:8.2f} MB  {os.path.relpath(f'{d}/{f}', out)}")
print(f"{total / 1e6:8.2f} MB  total")
