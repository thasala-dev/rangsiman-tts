"""Make phoneme-input copies of the training sets: data/<name>_ph/{train,val}.jsonl with
text = rangsiman_g2p carrier string (latents are shared via symlink). Rows whose G2P output still
contains Thai letters or digits (unknown words) are dropped so text and audio stay aligned.

    python tools/prep_phonemes.py data/tsync2 data/porjai
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import rangsiman_g2p as R  # noqa: E402

BAD = re.compile(r"[฀-๿0-9]")


def main():
    for src in sys.argv[1:]:
        src = src.rstrip("/")
        dst = src + "_ph"
        os.makedirs(dst, exist_ok=True)
        if not os.path.exists(f"{dst}/latents"):
            os.symlink(os.path.abspath(f"{src}/latents"), f"{dst}/latents")
        for split in ("train", "val"):
            kept = dropped = 0
            with open(f"{dst}/{split}.jsonl", "w", encoding="utf-8") as f:
                for line in open(f"{src}/{split}.jsonl", encoding="utf-8"):
                    r = json.loads(line)
                    ipa = R.g2p().convert(r["text"])
                    if BAD.search(ipa):
                        dropped += 1
                        continue
                    r["thai"], r["ipa"] = r["text"], ipa
                    r["text"] = " ".join("".join(R.carriers()[u] for u in w) for w in R.ipa_units(ipa))
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    kept += 1
            print(f"{dst}/{split}: kept={kept} dropped={dropped}")


if __name__ == "__main__":
    main()
