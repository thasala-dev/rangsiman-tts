import json

import numpy as np
import torch
import torchaudio

SR, HOP = 24000, 600


def misaligned(r):
    """Signs of a lost alignment: a pause over 2 s, or 8 tokens in a row squeezed into the one-frame minimum."""
    run = 0
    for t, n in zip([0] + r["ids"] + [0], r["dur"]):
        run = run + 1 if n == 1 else 0
        if run >= 8 or (n > 80 and t < 178) or (n > 40 and t >= 178):
            return True
    return False


class Cache:
    """Flat cache written by prep.py; `durs` (from align.py) adds one duration per token, pads included."""

    def __init__(self, d, durs=False):
        self.rows = [json.loads(l) for l in open(d + "/manifest.jsonl", encoding="utf-8")]
        self.wav = np.memmap(d + "/wav.i16", dtype=np.int16, mode="r")
        self.f0 = np.memmap(d + "/f0.f32", dtype=np.float32, mode="r")
        if durs:
            for r, x in zip(self.rows, json.load(open(d + "/durations.json")), strict=True):
                r["dur"] = x
        self.train = [i for i, r in enumerate(self.rows) if r["split"] == "train" and not (durs and misaligned(r))]
        self.val = [i for i, r in enumerate(self.rows) if r["split"] == "val"]

    def batch(self, idx, device):
        rs = [self.rows[i] for i in idx]
        T, L = max(r["T"] for r in rs), max(len(r["ids"]) for r in rs) + 2
        wav = torch.zeros(len(rs), T * HOP)
        f0 = torch.zeros(len(rs), 2 * T)
        ids = torch.zeros(len(rs), L, dtype=torch.long)
        dur = torch.zeros(len(rs), L, dtype=torch.long)
        for k, r in enumerate(rs):
            p, t = r["pos"], r["T"]
            wav[k, : t * HOP] = torch.from_numpy(self.wav[p * HOP: (p + t) * HOP].astype(np.float32) / 32767)
            f0[k, : 2 * t] = torch.from_numpy(np.array(self.f0[2 * p: 2 * (p + t)]))
            ids[k, 1: 1 + len(r["ids"])] = torch.tensor(r["ids"])
            if "dur" in r:
                dur[k, : len(r["dur"])] = torch.tensor(r["dur"])
        mv = lambda x: x.to(device, non_blocking=True)  # noqa: E731
        return dict(wav=mv(wav), f0=mv(f0), ids=mv(ids), dur=mv(dur), spk=torch.tensor([r["spk"] for r in rs], device=device),
                    L=torch.tensor([len(r["ids"]) + 2 for r in rs]), T=torch.tensor([r["T"] for r in rs]))


def bucket_batches(rows, idx, max_frames, rng, max_items=32):
    """Random batches of similar length holding at most max_frames padded frames."""
    idx = sorted(idx, key=lambda i: rows[i]["T"] * rng.uniform(0.92, 1.08))
    out, cur = [], []
    for i in idx:
        if cur and (len(cur) >= max_items or max(rows[i]["T"], rows[cur[-1]]["T"]) * (len(cur) + 1) > max_frames):
            out.append(cur)
            cur = []
        cur.append(i)
    out.append(cur)
    rng.shuffle(out)
    return out


class KokoroMel(torch.nn.Module):
    """The normalized log mel of StyleTTS2/Kokoro (80 frames a second)."""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)

    def forward(self, w):
        return (torch.log(1e-5 + self.mel(w.float())) + 4) / 4


def energy(mel):
    return torch.log(torch.exp(mel * 4 - 4).norm(dim=1))
