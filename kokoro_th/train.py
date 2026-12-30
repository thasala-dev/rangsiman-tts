"""Kokoro-82M (Apache-2.0) -> Thai. One joint stage: teacher-forced durations, F0 and energy for the decoder,
direct supervision of the duration, F0 and energy predictors, mel + GAN losses on random slices.
One learned 256-dim style per voice (0-127 decoder, 128-255 prosody), so Kokoro's own runtime can play the result.

    python kokoro_th/train.py --data kokoro_th/data --out kokoro_th/runs/trial --deadline-epoch ...
Resumes from <out>/last.pt. Stops at the deadline, at --steps, or when <out>/STOP appears; always saves first.
"""
import argparse
import contextlib
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HOP, SR, Cache, KokoroMel, bucket_batches, energy  # noqa: E402
from discriminators import MultiPeriodDiscriminator, discriminator_loss, feature_loss, generator_loss  # noqa: E402
from kokoro import KModel  # noqa: E402
from th_text import IDS, N_TOKEN, init_symbols, tokenize  # noqa: E402

VOICES = ["kanya", "mint", "kawin", "korn"]


def load_base(d):
    m = KModel(repo_id="hexgrad/Kokoro-82M", config=d + "/config.json", model=d + "/kokoro-v1_0.pth")
    sd = torch.load(d + "/kokoro-v1_0.pth", map_location="cpu", weights_only=True)
    for k, part in sd.items():  # KModel loads with strict=False: make sure nothing was silently skipped
        miss = getattr(m, k).load_state_dict({n.removeprefix("module."): v for n, v in part.items()}, strict=False)
        # AdaIN's affine weights are identity placeholders added for ONNX export; the checkpoint never had them
        extra = [n for n in miss.missing_keys if "position_ids" not in n and not n.endswith((".norm.weight", ".norm.bias"))]
        assert not extra and not [n for n in miss.unexpected_keys if "position_ids" not in n], (k, miss)
    return m


def extend_vocab(m):
    """Rows for the Thai units, started from the closest Kokoro symbols."""
    v = m.vocab
    for mod, name in ((m.bert.embeddings, "word_embeddings"), (m.text_encoder, "embedding")):
        old = getattr(mod, name)
        new = nn.Embedding(N_TOKEN, old.weight.shape[1], padding_idx=old.padding_idx)
        with torch.no_grad():
            new.weight[: old.weight.shape[0]] = old.weight
            for u, i in IDS.items():
                sym, tone = init_symbols(u)
                e = old.weight[[v[c] for c in sym]].mean(0)
                new.weight[i] = e if tone is None else e + 0.5 * old.weight[v[tone]]
        setattr(mod, name, new)
    m.bert.config.vocab_size = N_TOKEN


class Net(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.k = load_base(base)
        extend_vocab(self.k)
        f, h = (torch.load(f"{base}/{n}.pt", map_location="cpu", weights_only=True).mean(0)[0] for n in ("af_heart", "am_michael"))
        self.style = nn.Parameter(torch.stack([f, f, h, h]).clone())

    def encode(self, ids, L, style):
        k = self.k
        mask = torch.arange(ids.shape[1], device=ids.device)[None] >= L.to(ids.device)[:, None]
        d_en = k.bert_encoder(k.bert(ids, attention_mask=(~mask).int())).transpose(-1, -2)
        d = k.predictor.text_encoder(d_en, style[:, 128:], L, mask)
        x = nn.utils.rnn.pack_padded_sequence(d, L, batch_first=True, enforce_sorted=False)
        x, _ = nn.utils.rnn.pad_packed_sequence(k.predictor.lstm(x)[0], batch_first=True)
        return d, k.predictor.duration_proj(x), k.text_encoder(ids, L, mask), mask

    @torch.no_grad()
    def synth(self, ids, spk, speed=1.0):
        ids = torch.tensor([[0, *ids, 0]], device=self.style.device)
        return self.k.forward_with_tokens(ids, self.style[spk: spk + 1], speed)[0].float().cpu()


class MelLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = nn.ModuleList([torchaudio.transforms.MelSpectrogram(SR, n, n_mels=b, hop_length=n // 4, power=1, f_max=12000)
                                for n, b in ((512, 40), (1024, 80), (2048, 120))])

    def forward(self, a, b):
        return sum(F.l1_loss(torch.log(m(a) + 1e-4), torch.log(m(b) + 1e-4)) for m in self.m) / len(self.m)


def semitones(f):
    return 12 * torch.log2(f.clamp(min=50) / 55)


class PitchCritic(nn.Module):
    """Judges a pitch contour given the tokens it belongs to, so the predictor cannot settle for the average contour."""

    def __init__(self, h=96):
        super().__init__()
        self.emb = nn.Embedding(N_TOKEN, 48)
        self.c = nn.ModuleList([nn.utils.parametrizations.weight_norm(nn.Conv1d(i, o, 5, st, 2)) for i, o, st in
                                ((50, h, 1), (h, h, 2), (h, 2 * h, 2), (2 * h, 2 * h, 2), (2 * h, 2 * h, 1))])
        self.o = nn.utils.parametrizations.weight_norm(nn.Conv1d(2 * h, 1, 3, 1, 1))

    def forward(self, st, v, tok):
        x = torch.cat([(st * v)[:, None], v[:, None], self.emb(tok).transpose(1, 2)], 1)
        fm = []
        for c in self.c:
            x = F.leaky_relu(c(x), 0.1)
            fm.append(x)
        return self.o(x), fm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="/work/kokoro_th/base")
    ap.add_argument("--max-cer", type=float, default=0, help="train only on clips this clear in <data>/cer_medium.jsonl")
    ap.add_argument("--init", default="", help="start a new run from these weights (ema_*.pt) with a fresh optimizer")
    ap.add_argument("--init-disc", default="", help="last.pt whose discriminator goes with --init")
    ap.add_argument("--half-life", type=int, default=40000, help="steps in which the learning rate halves")
    ap.add_argument("--w-tone", type=float, default=0, help="weight of the pitch-shape losses (semitones, movement, critic)")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--frames", type=int, default=6000, help="padded 25 ms frames per batch")
    ap.add_argument("--max-items", type=int, default=12)
    ap.add_argument("--slice", type=int, default=64, help="decoder slice in 25 ms frames")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--adv-start", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--gpu-gb", type=float, default=24)
    ap.add_argument("--deadline-epoch", type=float, default=0)
    a = ap.parse_args()
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(1)
    from evaluate import load_asr, score
    load_asr()
    os.makedirs(a.out, exist_ok=True)
    C, rng = Cache(a.data, durs=True), random.Random(1)
    if a.max_cer:
        cer = {r["n"]: r["cer"] for r in map(json.loads, open(a.data + "/cer_medium.jsonl", encoding="utf-8"))}
        C.train = [i for i in C.train if cer[i] <= a.max_cer]
    print("training clips", len(C.train), "of", sum(r["split"] == "train" for r in C.rows), "hours",
          round(sum(C.rows[i]["T"] for i in C.train) * HOP / SR / 3600, 2), flush=True)
    net = Net(a.base).to(dev).train()
    net.k.bert.eval()  # Albert dropout off; it keeps receiving gradients
    ema = {n: p.detach().clone() for n, p in net.named_parameters()}
    disc = MultiPeriodDiscriminator().to(dev)
    crit = PitchCritic().to(dev)
    oc = torch.optim.AdamW(crit.parameters(), 2e-4, betas=(0.8, 0.99))
    mel_fn, mel_loss = KokoroMel().to(dev), MelLoss().to(dev)
    emb = [net.k.bert.embeddings.word_embeddings.weight, net.k.text_encoder.embedding.weight, net.style]
    ei, bi = {id(p) for p in emb}, {id(p) for p in net.k.bert.parameters()}
    groups = [dict(params=emb, lr=5 * a.lr, weight_decay=0.0),
              dict(params=[p for p in net.k.bert.parameters() if id(p) not in ei], lr=0.2 * a.lr),
              dict(params=[p for p in net.parameters() if id(p) not in ei | bi], lr=a.lr)]
    og = torch.optim.AdamW(groups, betas=(0.8, 0.99), eps=1e-9, weight_decay=1e-4)
    od = torch.optim.AdamW(disc.parameters(), 2 * a.lr, betas=(0.8, 0.99), eps=1e-9)
    base_lr = [g["lr"] for g in og.param_groups]
    step, last = 0, a.out + "/last.pt"
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=True)
        net.load_state_dict(ck["net"]); disc.load_state_dict(ck["disc"]); og.load_state_dict(ck["og"]); od.load_state_dict(ck["od"])  # noqa: E702
        ema, step = ck["ema"], ck["step"]
        if "crit" in ck:
            crit.load_state_dict(ck["crit"]); oc.load_state_dict(ck["oc"])  # noqa: E702
        rng.seed(1000 + step)
        del ck
        print("resumed at", step, flush=True)
    elif a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)["net"])
        ema = {n: p.detach().clone() for n, p in net.named_parameters()}
        if a.init_disc:
            disc.load_state_dict(torch.load(a.init_disc, map_location="cpu", weights_only=True)["disc"])
        print("started from", a.init, flush=True)
    log = open(a.out + "/log.jsonl", "a")

    def save():
        torch.save(dict(net=net.state_dict(), ema=ema, disc=disc.state_dict(), og=og.state_dict(), od=od.state_dict(), crit=crit.state_dict(), oc=oc.state_dict(), step=step), last + ".tmp")
        os.replace(last + ".tmp", last)

    @contextlib.contextmanager
    def ema_weights():
        cur = {n: p.detach().clone() for n, p in net.named_parameters()}
        with torch.no_grad():
            for n, p in net.named_parameters():
                p.copy_(ema[n])
        net.eval()
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in net.named_parameters():
                    p.copy_(cur[n])
            net.train()
            net.k.bert.eval()

    def evaluate():
        with ema_weights():
            torch.save(dict(net=net.state_dict(), step=step), f"{a.out}/ema_{step}.pt")
            torch.cuda.empty_cache()
            try:
                r = score(lambda t, v: net.synth(tokenize(t), v).numpy(), f"{a.out}/eval_{step}", VOICES)
            except RuntimeError as ex:  # a failed measurement must not end the training; the weights are saved
                print("EVAL failed", step, repr(ex)[:300], flush=True)
                return
        print("EVAL", step, json.dumps(r), flush=True)
        log.write(json.dumps(dict(step=step, eval=r)) + "\n")
        log.flush()

    it, acc, t0, n0 = [], {}, time.time(), step
    while True:
        if step >= a.steps or os.path.exists(a.out + "/STOP") or (a.deadline_epoch and time.time() > a.deadline_epoch):
            break
        if not it:
            it = bucket_batches(C.rows, C.train, a.frames, rng, max_items=a.max_items)
        b = C.batch(it.pop(), dev)
        T, L, B = b["T"], b["L"], len(b["L"])
        lr_k = min(1.0, (step + 1) / 500) * 0.5 ** (step / a.half_life)
        for g, l0 in zip(og.param_groups, base_lr):
            g["lr"] = l0 * lr_k
        od.param_groups[0]["lr"] = 2 * a.lr * lr_k
        with torch.no_grad():
            N = energy(mel_fn(b["wav"])[..., : 2 * int(T.max())])
            own = torch.repeat_interleave(torch.arange(b["ids"].numel(), device=dev), b["dur"].flatten())  # token of each frame
            aln = torch.zeros(B, b["ids"].shape[1], int(T.max()), device=dev)
            fr = torch.arange(int(T.max()), device=dev)[None].expand(B, -1)
            ok = fr < T.to(dev)[:, None]
            aln[fr.new_tensor(range(B))[:, None].expand_as(fr)[ok], own % b["ids"].shape[1], fr[ok]] = 1
            S = min(a.slice, int(T.min()))
            st = [rng.randint(0, int(t) - S) for t in T]
            cut = lambda x, r: torch.stack([x[k, ..., s * r: (s + S) * r] for k, s in enumerate(st)])  # noqa: E731
            y = cut(b["wav"], HOP)[:, None]
        style = net.style[b["spk"]]
        with torch.autocast("cuda", torch.bfloat16):
            d, dl, t_en, mask = net.encode(b["ids"], L, style)
            f0_p, n_p = net.k.predictor.F0Ntrain(d.transpose(-1, -2) @ aln, style[:, 128:])
            wav = net.k.decoder(cut(t_en @ aln, 1), cut(b["f0"], 2), cut(N, 2), style[:, :128])
        wav = wav.float().reshape(B, 1, -1)
        assert wav.shape == y.shape, (wav.shape, y.shape)
        dl, m = dl.float(), ~mask
        tgt = (torch.arange(dl.shape[-1], device=dev)[None, None] < b["dur"][..., None]).float()
        l_dur = F.l1_loss(torch.sigmoid(dl).sum(-1)[m], b["dur"].clamp(max=dl.shape[-1]).float()[m])
        l_ce = F.binary_cross_entropy_with_logits(dl[m], tgt[m])
        ok2 = ok.repeat_interleave(2, 1)
        l_f0 = F.smooth_l1_loss(f0_p.float()[ok2] / 10, b["f0"][ok2] / 10)
        l_n = F.smooth_l1_loss(n_p.float()[ok2], N[ok2])
        l_mel = mel_loss(wav[:, 0], y[:, 0])
        loss = 15 * l_mel + l_dur + 20 * l_ce + l_f0 + l_n
        parts = dict(mel=l_mel, dur=l_dur, ce=l_ce, f0=l_f0, n=l_n)
        if a.w_tone:
            fp, ft = f0_p.float(), b["f0"]
            v = (ok2 & (ft > 50)).float()
            sp, st_ = semitones(fp), semitones(ft)
            l_st = (F.smooth_l1_loss(sp, st_, reduction="none") * v).sum() / v.sum()
            l_mv = 0.0
            for lag in (4, 10):  # 50 and 125 ms: the movement that tells the tones apart
                w = v[:, lag:] * v[:, :-lag]
                l_mv = l_mv + (F.smooth_l1_loss(sp[:, lag:] - sp[:, :-lag], st_[:, lag:] - st_[:, :-lag], reduction="none") * w).sum() / w.sum() / 2
            tok = (aln * b["ids"][:, :, None]).sum(1).long().repeat_interleave(2, 1)
            mid = torch.stack([semitones(ft[k][v[k] > 0]).median() for k in range(B)])[:, None]
            np_, nt_ = (sp - mid) / 6, (st_ - mid) / 6
            dr, dg = crit(nt_, v, tok)[0], crit(np_.detach(), v, tok)[0]
            l_cd = ((1 - dr) ** 2).mean() + (dg ** 2).mean()
            oc.zero_grad()
            l_cd.backward()
            nn.utils.clip_grad_norm_(crit.parameters(), 5.0)
            oc.step()
            parts |= dict(st=l_st, mv=l_mv, cd=l_cd)
            loss = loss + a.w_tone * (l_st + 2 * l_mv)
            if step >= 300:
                crit.requires_grad_(False)
                g_, fg_ = crit(np_, v, tok)
                with torch.no_grad():
                    fr_c = crit(nt_, v, tok)[1]
                l_cg, l_cf = ((1 - g_) ** 2).mean(), sum(F.l1_loss(x, y_) for x, y_ in zip(fg_, fr_c))
                loss = loss + a.w_tone * (l_cg + l_cf)
                parts |= dict(cg=l_cg, cf=l_cf)
                crit.requires_grad_(True)
            with torch.no_grad():  # predicted pitch spread as a share of the teacher's
                parts["spread"] = ((np_ - (np_ * v).sum(1, True) / v.sum(1, True)).pow(2) * v).sum().sqrt() / \
                                  ((nt_ - (nt_ * v).sum(1, True) / v.sum(1, True)).pow(2) * v).sum().sqrt()
        if step >= a.adv_start:
            with torch.autocast("cuda", torch.bfloat16):
                r, g, _, _ = disc(y, wav.detach())
            l_d = discriminator_loss(r, g)
            od.zero_grad()
            l_d.backward()
            nn.utils.clip_grad_norm_(disc.parameters(), 50.0)
            od.step()
            disc.requires_grad_(False)
            with torch.autocast("cuda", torch.bfloat16):
                _, g, fr_, fg = disc(y, wav)
            l_fm, l_g = feature_loss(fr_, fg), generator_loss(g)
            loss = loss + l_fm + l_g
            parts |= dict(d=l_d, fm=l_fm, g=l_g)
        og.zero_grad()
        loss.backward()
        disc.requires_grad_(True)
        gn = nn.utils.clip_grad_norm_(net.parameters(), 20.0)
        if torch.isfinite(gn):
            og.step()
        else:
            acc["skipped"] = acc.get("skipped", 0) + 1
        step += 1
        with torch.no_grad():
            ps = [p for _, p in net.named_parameters()]
            torch._foreach_lerp_([ema[n] for n, _ in net.named_parameters()], ps, 1 - min(0.999, (1 + step) / (10 + step)))
        for k, v in (parts | dict(gn=gn)).items():
            acc[k] = acc.get(k, 0) + float(v)
        if step % 50 == 0:
            r = {k: round(v / (1 if k == "skipped" else 50), 4) for k, v in acc.items()}
            r = dict(step=step, it_s=round((step - n0) / (time.time() - t0), 2), gb=round(torch.cuda.max_memory_reserved() / 2**30, 1), **r)
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
            acc = {}
            assert r.get("skipped", 0) < 25, "gradients are not finite"
        if step % a.save_every == 0:
            save()
        if step % a.eval_every == 0:
            evaluate()
            t0, n0 = time.time(), step
    if step > 0:
        save()
        if step % a.eval_every:
            evaluate()
    print("stopped at step", step, flush=True)


if __name__ == "__main__":
    main()
