"""Frame log-posteriors (25 ms) of the aligner for every clip, for choosing between pronunciations: <data>/post.f16
    nice -n 10 python kokoro_th/post.py kokoro_th/data <part> <parts>
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from align import BLANK, NC, Aligner  # noqa: E402
from common import Cache, KokoroMel  # noqa: E402

d, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(5)
C = Cache(d)
tot = C.rows[-1]["pos"] + C.rows[-1]["T"]
out = np.memmap(d + "/post.f16", dtype=np.float16, mode="r+", shape=(tot, NC))
net, mel = Aligner(), KokoroMel()
net.load_state_dict(torch.load(d + "/aligner.pt", map_location="cpu", weights_only=True))
net.eval()
idx = sorted(range(len(C.rows)), key=lambda i: C.rows[i]["T"])[k::n]
with torch.no_grad():
    for s in range(0, len(idx), 16):
        ch = idx[s: s + 16]
        b = C.batch(ch, "cpu")
        lp = net(mel(b["wav"])[..., : b["wav"].shape[1] // 300])
        lp[..., BLANK] = -1e4
        lp = F.log_softmax(lp, -1)
        lp = ((lp[:, 0::2] + lp[:, 1::2]) / 2).clamp(min=-60).numpy()
        for j, i in enumerate(ch):
            r = C.rows[i]
            out[r["pos"]: r["pos"] + r["T"]] = lp[j, : r["T"]]
        if s % 1600 == 0:
            print(s, len(idx), flush=True)
out.flush()
print("done", flush=True)
