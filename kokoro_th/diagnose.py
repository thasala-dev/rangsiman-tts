"""Which part limits clarity? The same validation clips as: the teacher recording, the decoder with the recording's own
timing, pitch and energy, the same with predicted pitch and energy, and full synthesis. Score with rescore.py.

    python kokoro_th/diagnose.py <ema.pt> <out dir> [clips]
"""
import json
import os
import sys

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Cache, KokoroMel, energy  # noqa: E402
from train import Net  # noqa: E402

if __name__ == "__main__":
    ck, out = sys.argv[1:3]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    torch.set_num_threads(5)
    torch.manual_seed(0)
    C, mel = Cache("/work/kokoro_th/data", durs=True), KokoroMel()
    net = Net("/work/kokoro_th/base")
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["net"])
    net.eval()
    os.makedirs(out, exist_ok=True)
    rows = []
    for j, i in enumerate(sorted(C.val, key=lambda i: C.rows[i]["T"])[:n]):
        r, b = C.rows[i], C.batch([i], "cpu")
        T = int(b["T"][0])
        with torch.no_grad():
            st = net.style[b["spk"]]
            d, _, t_en, _ = net.encode(b["ids"], b["L"], st)
            aln = torch.zeros(1, b["ids"].shape[1], T)
            aln[0, torch.repeat_interleave(torch.arange(b["ids"].shape[1]), b["dur"][0]), torch.arange(T)] = 1
            f0, en = net.k.predictor.F0Ntrain(d.transpose(-1, -2) @ aln, st[:, 128:])
            N = energy(mel(b["wav"])[..., : 2 * T])
            dec = lambda f, e: net.k.decoder(t_en @ aln, f, e, st[:, :128]).reshape(-1)  # noqa: E731
            wavs = dict(a_teacher=b["wav"][0], b_true_prosody=dec(b["f0"], N), c_pred_pitch=dec(f0, en), d_full=net.synth(r["ids"], r["spk"]))
        for k, w in wavs.items():
            sf.write(f"{out}/{j + 1:02d}_{k}.wav", w.numpy(), 24000)
            rows.append(dict(i=j, v=k, t=r["text"], sec=round(len(w) / 24000, 2)))
    json.dump(rows, open(out + "/cer.json", "w"), ensure_ascii=False, indent=1)
