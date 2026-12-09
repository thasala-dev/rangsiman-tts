"""Rangsiman TTS demo (Hugging Face Space, Gradio). License: CC0 1.0.

Runs on a free CPU Space. The model is downloaded from thasaladev/rangsiman-tts, or read from
RANGSIMAN_MODEL_DIR when set (local testing).
"""

import os
import sys
import time

import gradio as gr
import numpy as np
from huggingface_hub import snapshot_download

MODEL_DIR = os.environ.get("RANGSIMAN_MODEL_DIR") or snapshot_download("thasaladev/rangsiman-tts")
sys.path.insert(0, MODEL_DIR)
from rangsiman_tts import VOICES, RangsimanTTS  # noqa: E402  (ships with the model)

tts = RangsimanTTS(model_dir=MODEL_DIR)
SR = 44100
MAX_CHARS = 400
CHOICES = [(f"{th} · {name} ({'หญิง' if g == 'F' else 'ชาย'})", name) for name, th, _, g in VOICES]
STYLES = {name: tts.get_voice_style(name) for name, *_ in VOICES}

EXAMPLES = [
    ["สวัสดีครับ ยินดีที่ได้รู้จัก วันนี้อากาศดีมาก", "tawan"],
    ["ไม้ใหม่ไม่ไหม้ ใครขายไข่ไก่", "fah"],
    ["ราคาสินค้าชิ้นนี้ 1,250 บาท ลดเหลือ 999 บาท", "pim"],
    ["กรุณารอสักครู่ เจ้าหน้าที่กำลังตรวจสอบข้อมูลของท่าน", "nont"],
    ["ปัญญาประดิษฐ์กำลังเปลี่ยนแปลงโลกของเรา", "mali"],
]


def speak(text, voice, speed, steps):
    text = (text or "").strip()
    if not text:
        raise gr.Error("กรุณาพิมพ์ข้อความ · Please enter some text.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"ข้อความยาวเกิน {MAX_CHARS} ตัวอักษร · Text is limited to {MAX_CHARS} characters.")
    t0 = time.time()
    wav, dur = tts.synthesize(text, voice_style=STYLES[voice], lang="th", speed=float(speed), total_steps=int(steps))
    wav = np.asarray(wav, np.float32).reshape(-1)
    took = time.time() - t0
    audio_s = len(wav) / SR
    info = f"เสียง {audio_s:.1f} วินาที · สร้างใน {took:.2f} วินาที (CPU) · real-time factor {took / max(audio_s, 1e-6):.2f}"
    return (SR, (np.clip(wav, -1, 1) * 32767).astype(np.int16)), info


with gr.Blocks(title="Rangsiman TTS demo") as demo:
    gr.Markdown(
        "# Rangsiman TTS\n"
        "เสียงพูดภาษาไทยบนเครื่อง (~100 MB, CPU) ปรับจาก Supertonic-3 · "
        "[Model](https://huggingface.co/thasaladev/rangsiman-tts) · "
        "[Project page](https://thasala-dev.github.io/rangsiman-tts)\n\n"
        "**ใช้เพื่อการไม่แสวงหาผลกำไรเท่านั้น · Non-commercial use only.** "
        "ห้ามใช้เลียนเสียงหรือแอบอ้างเป็นบุคคลอื่น"
    )
    with gr.Row():
        with gr.Column(scale=3):
            text = gr.Textbox(label="ข้อความภาษาไทย · Thai text", lines=4, max_lines=8,
                              value=EXAMPLES[0][0], placeholder="พิมพ์ข้อความภาษาไทย…")
            voice = gr.Dropdown(CHOICES, value="tawan", label="เสียง · Voice")
            with gr.Accordion("ตั้งค่า · Settings", open=False):
                speed = gr.Slider(0.8, 1.3, value=1.0, step=0.05, label="ความเร็ว · Speed (1.0 แนะนำ)")
                steps = gr.Slider(4, 16, value=8, step=1, label="Steps (มาก = ช้าแต่ละเอียดขึ้น)")
            btn = gr.Button("พูด · Speak", variant="primary")
        with gr.Column(scale=2):
            audio = gr.Audio(label="ผลลัพธ์ · Output", type="numpy", autoplay=True)
            info = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=[text, voice])
    btn.click(speak, [text, voice, speed, steps], [audio, info])
    text.submit(speak, [text, voice, speed, steps], [audio, info])

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
