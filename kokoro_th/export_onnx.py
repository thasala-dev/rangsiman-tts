"""Checkpoint -> one ONNX graph with the inputs of Kokoro's own ONNX runtimes, plus the voices.

    python kokoro_th/export_onnx.py kokoro_th/runs/clear/ema_56000.pt kokoro_th/runs/onnx

input_ids [1, T] int64 (0-padded at both ends), style [1, 256], speed [1] -> waveform [S] at 24 kHz, durations [T].
The graph is written out for one unpadded sentence; it is checked against the training code with the noise switched off.
"""
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import conv1d, conv_transpose1d, interpolate, pad
from torch.nn.utils import parametrize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import VOICES, Net  # noqa: E402
from th_text import tokenize  # noqa: E402


class RealSTFT(nn.Module):
    """torch.stft / torch.istft of the generator with convolutions: the same reflect padding, bins and window envelope."""

    def __init__(self, n, hop):
        super().__init__()
        assert n % hop == 0
        self.n, self.hop = n, hop
        w = torch.hann_window(n, dtype=torch.float64)
        a = 2 * torch.pi * torch.outer(torch.arange(n // 2 + 1), torch.arange(n)).double() / n
        env = (w ** 2)[::hop].sum()  # constant overlap-add of the squared window
        g = torch.full((n // 2 + 1, 1), 2.0, dtype=torch.float64)
        g[0] = g[-1] = 1
        for name, x in dict(fr=torch.cos(a) * w, fi=-torch.sin(a) * w, br=g * torch.cos(a) * w / n / env, bi=-g * torch.sin(a) * w / n / env).items():
            self.register_buffer(name, x.float()[:, None])

    def transform(self, x):
        x = pad(x[:, None], (self.n // 2, self.n // 2), mode="reflect")
        r, i = conv1d(x, self.fr, stride=self.hop), conv1d(x, self.fi, stride=self.hop)
        # ONNX has no atan2
        safe = torch.where(r.abs() < 1e-12, torch.full_like(r, 1e-12), r)
        turn = torch.where(i < 0, torch.full_like(r, -torch.pi), torch.full_like(r, torch.pi))
        return torch.sqrt(r * r + i * i), torch.atan(i / safe) + torch.where(safe < 0, turn, torch.zeros_like(r))

    def inverse(self, mag, ph):
        y = conv_transpose1d(mag * torch.cos(ph), self.br, stride=self.hop) + conv_transpose1d(mag * torch.sin(ph), self.bi, stride=self.hop)
        return y[..., self.n // 2: -(self.n // 2)]


class Source(nn.Module):
    """SourceModuleHnNSF + SineGen without its resampling round trip (it returns the frame values unchanged)."""

    def __init__(self, src, noise):
        super().__init__()
        g = src.l_sin_gen
        self.linear, self.up, self.sr, self.amp, self.std, self.thr, self.noise = src.l_linear, g.upsample_scale, g.sampling_rate, g.sine_amp, g.noise_std, g.voiced_threshold, noise
        self.register_buffer("h", torch.arange(1, g.dim + 1).float()[None, :, None])

    def forward(self, f0):  # [1, frames] at 80 per second
        ph = torch.cumsum(torch.remainder(f0[:, None] * self.h / self.sr, 1.0), 2) * 2 * torch.pi * self.up
        sine = torch.sin(interpolate(ph, scale_factor=float(self.up), mode="linear")) * self.amp
        uv = interpolate((f0[:, None] > self.thr).float(), scale_factor=float(self.up), mode="nearest")
        n = (uv * self.std + (1 - uv) * self.amp / 3) * torch.randn_like(sine) * self.noise
        return torch.tanh(self.linear((sine * uv + n).transpose(1, 2)))[..., 0]


class Export(nn.Module):
    def __init__(self, net, noise=1.0):
        super().__init__()
        self.k = k = net.k
        for m in list(k.modules()):
            if parametrize.is_parametrized(m):
                parametrize.remove_parametrizations(m, "weight")
        g = k.decoder.generator
        self.stft, self.source = RealSTFT(g.stft.filter_length, g.stft.hop_length), Source(g.m_source, noise)

    def forward(self, input_ids, style, speed):
        k, p, s = self.k, self.k.predictor, style[:, 128:]
        d = k.bert_encoder(k.bert(input_ids))
        tile = s[:, None].expand(-1, input_ids.shape[1], -1)
        d = torch.cat([d, tile], 2)
        for b in p.text_encoder.lstms:
            d = b(d)[0] if isinstance(b, nn.LSTM) else torch.cat([b(d, s), tile], 2)
        dur = torch.round(torch.sigmoid(p.duration_proj(p.lstm(d)[0])).sum(-1) / speed).clamp(min=1)[0]
        end = torch.cumsum(dur, 0)
        own = (torch.arange(end[-1].long(), device=end.device)[:, None] >= end[None]).long().sum(1)  # token of each frame
        f0, n = p.F0Ntrain(d[:, own].transpose(1, 2), s)
        t = k.text_encoder.embedding(input_ids).transpose(1, 2)
        for c in k.text_encoder.cnn:
            t = c(t)
        t = k.text_encoder.lstm(t.transpose(1, 2))[0][:, own].transpose(1, 2)
        dec, st = k.decoder, style[:, :128]
        F0, N = dec.F0_conv(f0[:, None]), dec.N_conv(n[:, None])
        x, side = dec.encode(torch.cat([t, F0, N], 1), st), torch.cat([dec.asr_res(t), F0, N], 1)
        for b in dec.decode:  # the last block is the one that upsamples
            x = b(torch.cat([x, side], 1), st)
        g = dec.generator
        har = torch.cat(self.stft.transform(self.source(f0)), 1)
        for i in range(g.num_upsamples):
            x = g.ups[i](nn.functional.leaky_relu(x, 0.1))
            if i == g.num_upsamples - 1:
                x = g.reflection_pad(x)
            x = x + g.noise_res[i](g.noise_convs[i](har), st)
            x = sum(g.resblocks[i * g.num_kernels + j](x, st) for j in range(g.num_kernels)) / g.num_kernels
        x = g.conv_post(nn.functional.leaky_relu(x))
        b = g.post_n_fft // 2 + 1
        return self.stft.inverse(torch.exp(x[:, :b]), torch.sin(x[:, b:]))[0, 0], dur.long()


TESTS = ["สวัสดีครับ", "ร้านกาแฟนี้เปิดตั้งแต่เจ็ดโมงเช้า", "กรุณารอสักครู่ เจ้าหน้าที่กำลังตรวจสอบข้อมูล ราคาสินค้าชิ้นนี้ 1,250 บาท และจะจัดส่งภายในสามวันทำการ"]


def load(ck):
    net = Net(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base"))
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["net"])
    return net.eval()


if __name__ == "__main__":
    import onnx
    import onnxruntime as ort
    ck, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(6)
    net, zero = load(ck), torch.zeros_like
    ids = [torch.tensor([[0, *tokenize(t), 0]]) for t in TESTS]
    style = net.style.detach()
    randn, torch.randn_like = torch.randn_like, lambda x: zero(x)
    ref = [net.k.forward_with_tokens(i, style[j % 4: j % 4 + 1], 0.87) for j, i in enumerate(ids)]
    torch.randn_like = randn
    np.savez(out + "/voices.npz", **{v: style[k: k + 1].numpy() for k, v in enumerate(VOICES)})
    names = ["input_ids", "style", "speed"]
    err = lambda a, b: f"len {len(a)}/{len(b)} SNR {10 * np.log10((b ** 2).sum() / ((a - b) ** 2).sum()):.1f} dB" if len(a) == len(b) else f"LEN {len(a)}/{len(b)}"  # noqa: E731
    for noise, f in ((0.0, "check.onnx"), (1.0, "model.onnx")):
        m = Export(net, noise).eval() if noise == 0 else m
        m.source.noise = noise
        sp = torch.tensor([0.87])
        with torch.no_grad():
            if noise == 0:
                for j, i in enumerate(ids):
                    print("torch rewrite vs training code", err(m(i, style[j % 4: j % 4 + 1], sp)[0].numpy(), ref[j][0].numpy()), flush=True)
            torch.onnx.export(m, (ids[1], style[1:2], sp), f"{out}/{f}", opset_version=17, input_names=names, output_names=["waveform", "durations"],
                              dynamic_axes={"input_ids": {1: "T"}, "waveform": {0: "S"}, "durations": {0: "T"}}, dynamo=False)
        onnx.checker.check_model(f"{out}/{f}")
        S = ort.InferenceSession(f"{out}/{f}", providers=["CPUExecutionProvider"])
        for j, i in enumerate(ids):
            t0 = time.time()
            a, d = S.run(None, {"input_ids": i.numpy(), "style": style[j % 4: j % 4 + 1].numpy(), "speed": np.array([0.87], np.float32)})
            print(f, err(a, ref[j][0].numpy()), "durations equal", bool((d == ref[j][1].numpy()).all()), f"RTF {(time.time() - t0) / (len(a) / 24000):.3f}", flush=True)
        print(f, round(os.path.getsize(f"{out}/{f}") / 1e6, 1), "MB", flush=True)
