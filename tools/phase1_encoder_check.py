"""Phase 1: can the community speech encoder (trained for Supertonic-2) produce
training targets (latents) for Supertonic-3, including for Thai speech?

Two tests:
  A. Latent round trip on S3's own speech:
       z_gen (S3 generator) -> vocoder -> wav -> encoder -> z_hat
     Measures whether the encoder lands in the same latent space S3 generates
     (relative error, cosine similarity, per-channel statistics).
  B. Thai Common Voice reconstruction:
       wav -> encoder -> S3 vocoder -> wav'
     Measures whether Thai speech survives: Whisper CER of original vs.
     reconstruction, plus log-mel L1.

    python tools/phase1_encoder_check.py --encoder speech-encoder.pt \
        --osttts-src <open-supertonic-tts>/src --cv th:th.parquet --cv en:en.parquet --cv vi:vi.parquet --n-clips 30
"""

import argparse
import io
import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import jiwer  # noqa: E402
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

SR = 44100


def load_encoder(path, src):
    sys.path.insert(0, src)
    from open_supertonic_tts.models.modules.components import ConvNextBlock
    from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import (
        SpeechEncoder, SpeechPreprocessor)
    torch.serialization.add_safe_globals([
        SpeechEncoder, ConvNextBlock, torch.nn.GELU, torch.nn.BatchNorm1d, torch.nn.ModuleList,
        torch.nn.Conv1d, torch.nn.Linear, torch.nn.LayerNorm, set])
    enc = torch.load(path, weights_only=True, map_location="cpu").eval()
    return enc, SpeechPreprocessor(sample_rate=SR).eval()


def rms_norm(x):
    return np.clip(x * (0.1 / max(np.sqrt(np.mean(x ** 2)), 1e-8)), -1, 1).astype(np.float32)


def encode(wav, enc, pre):
    """wav (T,) at 44.1 kHz -> compressed latent (144, T_lat)."""
    with torch.no_grad():
        z = enc(pre(torch.from_numpy(rms_norm(wav))[None]))  # (1, 24, T)
    B, C, T = z.shape
    if T % 6:
        z = torch.nn.functional.pad(z, (0, 6 - T % 6))
    T6 = z.shape[-1] // 6
    z = z.reshape(B, C, T6, 6).permute(0, 1, 3, 2).reshape(B, C * 6, T6)
    return z[0].numpy()


def log_mel(wav, pre):
    with torch.no_grad():
        return pre(torch.from_numpy(rms_norm(wav))[None])[0].numpy()


def mel_l1(a, b, pre):
    ma, mb = log_mel(a, pre), log_mel(b, pre)
    n = min(ma.shape[1], mb.shape[1])
    return float(np.abs(ma[:, :n] - mb[:, :n]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--osttts-src", required=True)
    ap.add_argument("--cv", action="append", required=True,
                    help="lang:path (parquet file or wav+txt folder), repeatable")
    ap.add_argument("--n-clips", type=int, default=30)
    ap.add_argument("--out", default="thai_test/phase1")
    ap.add_argument("--whisper", default="medium")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    enc, pre = load_encoder(a.encoder, a.osttts_src)
    from supertonic import TTS
    tts = TTS()
    voc = ort.InferenceSession(os.path.expanduser("~/.cache/supertonic3/onnx/vocoder.onnx"))
    decode = lambda z: voc.run(None, {"latent": z[None].astype(np.float32)})[0].reshape(-1)

    # capture generated latents by wrapping the vocoder session of the runtime
    captured = []
    eng = tts.model
    real = eng.vocoder_ort

    class Spy:
        def run(self, out, feeds):
            captured.append(feeds["latent"].copy())
            return real.run(out, feeds)
    eng.vocoder_ort = Spy()

    report = {"A_roundtrip": [], "B": {}}

    # ---------------- A: round trip on S3-generated speech
    gen_texts = [
        ("en", "The quick brown fox jumps over the lazy dog near the river bank."),
        ("en", "Please remember to bring your umbrella, it might rain this afternoon."),
        ("vi", "Hôm nay trời rất đẹp, chúng ta hãy đi dạo trong công viên."),
        ("ko", "오늘 날씨가 정말 좋네요. 같이 산책하러 갈까요?"),
        ("ja", "今日はとても良い天気ですね。散歩に行きましょう。"),
        ("id", "Selamat pagi, apa kabar? Semoga harimu menyenangkan."),
    ]
    gen_lat = []
    print("=== A. round trip: z_gen -> vocoder -> wav -> encoder -> z_hat ===")
    for i, (lang, text) in enumerate(gen_texts):
        captured.clear()
        voice = tts.get_voice_style(["M1", "F1", "M3", "F3", "M2", "F2"][i])
        tts.synthesize(text, voice_style=voice, lang=lang)
        z_gen = captured[-1][0]                     # (144, T_lat)
        w_gen = decode(z_gen)
        z_hat = encode(w_gen, enc, pre)
        n = min(z_gen.shape[1], z_hat.shape[1])
        zg, zh = z_gen[:, :n], z_hat[:, :n]
        voiced = np.abs(zg).mean(0) > 0              # ignore masked frames
        zg, zh = zg[:, voiced], zh[:, voiced]
        rel = float(np.linalg.norm(zh - zg) / np.linalg.norm(zg))
        cos = float((zg * zh).sum() / (np.linalg.norm(zg) * np.linalg.norm(zh)))
        w_hat = decode(z_hat)
        ml1 = mel_l1(w_gen, w_hat, pre)
        sf.write(f"{a.out}/A{i}_{lang}_gen.wav", w_gen, SR)
        sf.write(f"{a.out}/A{i}_{lang}_reencoded.wav", w_hat, SR)
        gen_lat.append(zg)
        report["A_roundtrip"].append(dict(lang=lang, rel_err=rel, cosine=cos, mel_l1=ml1))
        print(f"{lang}: rel_err={rel:.3f} cosine={cos:.3f} mel_L1(gen vs re-decoded)={ml1:.3f}")

    # ---------------- B: Common Voice reconstruction, Thai + baselines under identical conditions
    from faster_whisper import WhisperModel
    asr = WhisperModel(a.whisper, device="cpu", compute_type="int8")
    clean = lambda s: re.sub(r"[\s,.!?ๆ\-\"'“”。、？！]", "", s.lower())
    mel_f = librosa.mel_frequencies(n_mels=228, fmin=0.0, fmax=SR / 2)
    lowband = mel_f < 8000

    def cer(ref, path, lang):
        segs, _ = asr.transcribe(path, beam_size=5, language=lang)
        hyp = "".join(s.text for s in segs)
        return (min(jiwer.cer(clean(ref), clean(hyp)), 1.5) if clean(hyp) else 1.0), hyp.strip()

    def load_rows(path, n):
        if os.path.isdir(path):  # TSync2-style folder: X.wav + X.txt (first line, syllables split by "|")
            rows = []
            for w in sorted(f for f in os.listdir(path) if f.endswith(".wav"))[:n]:
                x, sr = sf.read(os.path.join(path, w))
                if x.ndim > 1:
                    x = x.mean(1)
                x, _ = librosa.effects.trim(x, top_db=35)
                txt = open(os.path.join(path, w[:-4] + ".txt"), encoding="utf-8").readline()
                ref = txt.replace("|", "").strip()
                if sr != SR:
                    x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=SR)
                rows.append((ref, x.astype(np.float32)))
            return rows
        rows, seen = [], set()
        for r in pq.read_table(path).to_pylist():
            if r["client_id"] in seen or (r.get("down_votes") or 0) > 0:
                continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
            if x.ndim > 1:
                x = x.mean(1)
            x, _ = librosa.effects.trim(x, top_db=35)
            if not 2.0 <= len(x) / sr <= 9.0:
                continue
            seen.add(r["client_id"])
            rows.append((r["sentence"], librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=SR)))
            if len(rows) >= n:
                break
        return rows

    lat_by_lang, summ = {}, {}
    for spec in a.cv:
        lang, path = spec.split(":", 1)
        rows = load_rows(path, a.n_clips)
        print(f"\n=== B[{lang}] Common Voice ({len(rows)} clips/speakers): wav -> encoder -> S3 vocoder ===")
        res, lats = [], []
        for i, (ref, x) in enumerate(rows):
            z = encode(x, enc, pre)
            lats.append(z[:, np.abs(z).mean(0) > 0])
            y = decode(z)
            fo, fr = f"{a.out}/B_{lang}{i:02d}_orig.wav", f"{a.out}/B_{lang}{i:02d}_recon.wav"
            sf.write(fo, rms_norm(x), SR)
            sf.write(fr, y, SR)
            c_o, h_o = cer(ref, fo, lang)
            c_r, h_r = cer(ref, fr, lang)
            mo, mr = log_mel(x, pre), log_mel(y, pre)
            n = min(mo.shape[1], mr.shape[1])
            d = np.abs(mo[:, :n] - mr[:, :n])
            res.append(dict(ref=ref, cer_orig=c_o, cer_recon=c_r, mel_l1=float(d.mean()),
                            mel_l1_lt8k=float(d[lowband].mean()), asr_orig=h_o, asr_recon=h_r))
            print(f"{lang}{i:02d} CER orig={c_o:.2f} recon={c_r:.2f} melL1={d.mean():.3f} <8k={d[lowband].mean():.3f} | {ref[:28]} | recon: {h_r[:28]}", flush=True)
        report["B"][lang] = res
        lat_by_lang[lang] = np.concatenate(lats, 1)
        summ[lang] = {k: float(np.mean([r[k] for r in res])) for k in ("cer_orig", "cer_recon", "mel_l1", "mel_l1_lt8k")}
        summ[lang]["delta_cer"] = summ[lang]["cer_recon"] - summ[lang]["cer_orig"]
        summ[lang]["delta_cer_median"] = float(np.median([r["cer_recon"] - r["cer_orig"] for r in res]))

    # ---------------- latent statistics vs S3 generator
    G = np.concatenate(gen_lat, 1)
    stats = {"generator": dict(mean=float(G.mean()), std=float(G.std()))}
    for lang, L in lat_by_lang.items():
        stats[lang] = dict(mean=float(L.mean()), std=float(L.std()),
                           per_channel_std_corr_vs_gen=float(np.corrcoef(G.std(1), L.std(1))[0, 1]),
                           per_channel_mean_corr_vs_gen=float(np.corrcoef(G.mean(1), L.mean(1))[0, 1]))
    report["latent_stats"] = stats
    report["summary"] = dict(
        A_rel_err_mean=float(np.mean([r["rel_err"] for r in report["A_roundtrip"]])),
        A_cosine_mean=float(np.mean([r["cosine"] for r in report["A_roundtrip"]])),
        A_mel_l1_mean=float(np.mean([r["mel_l1"] for r in report["A_roundtrip"]])),
        B=summ)
    print("\n=== latent stats ===", json.dumps(stats, indent=1))
    print("=== summary ===", json.dumps(report["summary"], indent=1))
    json.dump(report, open(f"{a.out}/report.json", "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
