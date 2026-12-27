"""Token durations for every clip, from an aligner trained on our own clips only (no third-party weights:
torchaudio's MMS aligner is CC-BY-NC). 1) CTC, 2) Viterbi alignment + frame classifier training, 3) final alignment.

    python kokoro_th/align.py --data kokoro_th/data [--ctc 3000 --ce 1500]
"""
import argparse
import json
import os
import random
import sys
import time

import numba
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Cache, KokoroMel, bucket_batches  # noqa: E402
from th_text import N_BASE, N_TOKEN, PAUSE_IDS  # noqa: E402

BLANK, SIL = 0, 1
NC = N_TOKEN - N_BASE + 2


def classes(ids):
    return torch.where(ids >= N_BASE, ids - N_BASE + 2, torch.full_like(ids, SIL))


class Aligner(nn.Module):
    def __init__(self, h=320):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(80, h, 5, padding=2), nn.GroupNorm(1, h), nn.GELU(), nn.Dropout(0.1),
                                  nn.Conv1d(h, h, 5, padding=2), nn.GroupNorm(1, h), nn.GELU(), nn.Dropout(0.1))
        self.rnn = nn.LSTM(h, h, 2, batch_first=True, bidirectional=True, dropout=0.1)
        self.out = nn.Linear(2 * h, NC)

    def forward(self, mel):
        x, _ = self.rnn(self.conv(mel).transpose(1, 2))
        return self.out(x).float()


@numba.njit(cache=True)
def viterbi(s):
    """s [frames, tokens] log scores -> monotonic path covering every token with at least one frame."""
    T, L = s.shape
    q = np.full((T, L), -1e12)
    back = np.zeros((T, L), np.uint8)
    q[0, 0] = s[0, 0]
    for t in range(1, T):
        for l in range(max(0, L - T + t), min(L, t + 1)):
            stay = q[t - 1, l]
            move = q[t - 1, l - 1] if l else -1e12
            if move > stay:
                q[t, l], back[t, l] = move + s[t, l], 1
            else:
                q[t, l] = stay + s[t, l]
    d = np.zeros(L, np.int64)
    l = L - 1
    for t in range(T - 1, -1, -1):
        d[l] += 1
        l -= back[t, l]
    return d, q[T - 1, L - 1] / T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ctc", type=int, default=3000)
    ap.add_argument("--ce", type=int, default=1500)
    ap.add_argument("--frames", type=int, default=6000)
    ap.add_argument("--gpu-gb", type=float, default=16)
    a = ap.parse_args()
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(0)
    C = Cache(a.data)
    rng = random.Random(0)
    mel_fn, net = KokoroMel().to(dev), Aligner().to(dev)
    nll_sum = lambda lp, y: F.nll_loss(lp.transpose(1, 2), y, ignore_index=-1)  # noqa: E731

    def logits(b):
        return net(mel_fn(b["wav"])[..., : b["wav"].shape[1] // 300])

    def align_all(idx):
        net.eval()
        durs, score = {}, {}
        order = sorted(idx, key=lambda i: C.rows[i]["T"])
        with torch.no_grad():
            for k in range(0, len(order), 24):
                ch = order[k: k + 24]
                b = C.batch(ch, dev)
                lp = logits(b)
                lp[..., BLANK] = -1e4
                lp = F.log_softmax(lp, -1)
                lp = (lp[:, 0::2] + lp[:, 1::2]) / 2  # 25 ms frames, as Kokoro counts durations
                s = lp.gather(2, classes(b["ids"])[:, None].expand(-1, lp.shape[1], -1)).double().cpu().numpy()
                for j, i in enumerate(ch):
                    d, sc = viterbi(s[j, : b["T"][j], : b["L"][j]])
                    durs[i], score[i] = d.tolist(), float(sc)
        net.train()
        return durs, score

    def run(steps, phase, durs=None):
        opt = torch.optim.AdamW(net.parameters(), 1e-3, betas=(0.9, 0.98), weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3 if phase == "ctc" else 7e-4, total_steps=steps, pct_start=0.1)
        it, t0, tot = [], time.time(), 0.0
        for n in range(1, steps + 1):
            if not it:
                it = bucket_batches(C.rows, C.train, a.frames, rng)
            ch = it.pop()
            b = C.batch(ch, dev)
            with torch.autocast("cuda", torch.bfloat16):
                lo = logits(b)
            y = classes(b["ids"])
            if phase == "ctc":
                lp = F.log_softmax(lo, -1)
                loss = F.ctc_loss(lp.transpose(0, 1), torch.cat([y[k, :l] for k, l in enumerate(b["L"])]), 2 * b["T"], b["L"],
                                  blank=BLANK, reduction="sum", zero_infinity=True) / b["T"].sum()
            else:
                tgt = torch.full(lo.shape[:2], -1, device=dev)
                for k, i in enumerate(ch):
                    e = torch.repeat_interleave(y[k, : b["L"][k]], torch.tensor(durs[i], device=dev) * 2)
                    tgt[k, : len(e)] = e
                loss = nll_sum(F.log_softmax(lo, -1), tgt)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            tot += loss.item()
            if n % 100 == 0:
                print(f"{phase} {n} loss {tot / 100:.3f} {n / (time.time() - t0):.1f} it/s", flush=True)
                tot = 0.0

    def per():
        import jiwer
        net.eval()
        ref, hyp = [], []
        with torch.no_grad():
            for k in range(0, len(C.val), 20):
                b = C.batch(C.val[k: k + 20], dev)
                g = logits(b).argmax(-1).cpu()
                y = classes(b["ids"]).cpu()
                for j in range(len(g)):
                    x = torch.unique_consecutive(g[j, : 2 * b["T"][j]])
                    hyp.append(" ".join(str(int(v)) for v in x if v > SIL))
                    ref.append(" ".join(str(int(v)) for v in y[j, : b["L"][j]] if v > SIL))
        net.train()
        return jiwer.wer(ref, hyp)

    run(a.ctc, "ctc")
    p1 = per()
    print("val token error after CTC", round(p1, 4), flush=True)
    every = C.train + C.val
    for _ in range(2):  # CTC posteriors are spiky: two rounds of Viterbi training give real token boundaries
        durs, _ = align_all(C.train)
        run(a.ce, "ce", durs)
    durs, score = align_all(every)
    # checks: pauses must be quiet, tokens must not be stuck at the one-frame floor
    q, loud, one, cnt = [], [], 0, 0
    for i in C.val:
        r, d = C.rows[i], durs[i]
        w = np.asarray(C.wav[r["pos"] * 600: (r["pos"] + r["T"]) * 600], np.float32).reshape(-1, 600) / 32767
        e = 10 * np.log10((w ** 2).mean(1) + 1e-9)
        t = 0
        for tok, n in zip([0] + r["ids"] + [0], d):
            (q if tok in PAUSE_IDS and n >= 3 else loud).extend(e[t: t + n] if tok not in PAUSE_IDS or n >= 3 else [])
            t += n
            if tok not in PAUSE_IDS:
                cnt += 1
                one += n == 1
    rep = dict(val_token_error=p1, pause_db=float(np.median(q)), speech_db=float(np.median(loud)), one_frame_share=one / cnt,
               score_p5=float(np.percentile(list(score.values()), 5)), score_med=float(np.median(list(score.values()))))
    print(json.dumps(rep), flush=True)
    assert all(sum(durs[i]) == C.rows[i]["T"] and min(durs[i]) >= 1 for i in every)
    json.dump([durs[i] for i in range(len(C.rows))], open(a.data + "/durations.json", "w"))
    json.dump(rep, open(a.data + "/align_report.json", "w"))
    torch.save(net.state_dict(), a.data + "/aligner.pt")


if __name__ == "__main__":
    main()
