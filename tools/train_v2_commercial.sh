#!/bin/bash
# Training recipe of Rangsiman TTS v2.0-preview (commercial use allowed): the steps that led to the released weights.
# Data: MOSS-TTS v1.5 synthetic Thai (Apache-2.0 model), Common Voice 17.0 Thai (CC0), Supertonic-3 rehearsal (OpenRAIL-M).
# No TSync2, no Porjai, no community speech encoder. Hardware used: one NVIDIA GB10, 24 GB memory cap.
#
# Expected beside the code: data/cv_th/raw (Common Voice parquet), data/rehearsal (tools/gen_rehearsal.py),
# ext/open-supertonic-tts (Apache-2.0 code), $ENC (tools/train_own_encoder.py), and the teacher clips in $MOSS
# (scripts/gen_dataset.py of the Rangsiman MOSS repository).
#
# The released run went through several rounds: Common Voice was 27 h up to G3 and 46.5 h from G7. This script prepares the
# larger set once, so a rerun is close to the release but not identical. tools/prep_cv.py now also drops the clips
# whose sentence is in thai_test/; the released model was trained before that fix.
set -euo pipefail
P=${PYTHON:-python}
MOSS=${MOSS:?folder with the MOSS-TTS teacher clips (train.jsonl, val.jsonl, wavs/)}
ENC=${ENC:-runs/own_enc4/encoder-best.pt}
OST=${OST:-ext/open-supertonic-tts/src}
R=runs/com
export RTS_GPU_GB=${RTS_GPU_GB:-24}
mkdir -p $R/stage_a $R/stage_b $R/stage_g3 $R/stage_g7

# 1. latents
$P tools/prep_moss_th.py --src "$MOSS" --splits train val --encoder $ENC --osttts-src $OST --out data/moss_th --device cuda
$P tools/prep_moss_th.py --merge --out data/moss_th
$P tools/prep_cv.py --encoder $ENC --osttts-src $OST --out data/cv_ph_own --target 48560 --device cuda
$P tools/prep_cv.py --merge --out data/cv_ph_own

# 2. A: Thai character embeddings and styles. B: text encoder and cross-attention, still from Thai letters
$P tools/train_stage_a.py --data data/moss_th --out $R/stage_a --steps 3000 --device cuda
A=$R/stage_a/trainable_03000.pt
$P tools/train_stage_b.py --init $A --data data/moss_th --steps 5000 --eval-every 1000 --device cuda --out $R/stage_b

# 3. G: phoneme input. G3 = 10k steps, then G7 = 8k more
G="--phonemes rangsiman_phonemes.json --data data/moss_th_ph --extra-data data/cv_ph_own --extra-frac 0.4
   --extra-max-lat 150 --rehearsal data/rehearsal --reh-frac 0.2 --warmup 300 --eval-every 1000 --device cuda"
$P tools/train_stage_b.py --init $A --resume $R/stage_b/stage_b_05000.pt $G --lr-net 3e-5 --steps 10000 --out $R/stage_g3
$P tools/train_stage_b.py --init $A --resume $R/stage_g3/stage_b_10000.pt $G --lr-net 2e-5 --steps 8000 --out $R/stage_g7

# 4. export (ten preset voices only), int8, evaluation
$P tools/export_rangsiman.py --state $R/stage_g7/stage_b_08000.pt --out export/rangsiman-tts-commercial-fp32 \
  --commercial --card MODEL_CARD_COMMERCIAL.md
$P tools/compress_rangsiman.py export/rangsiman-tts-commercial-fp32 export/rangsiman-tts-commercial --vf-weight-only
$P tools/eval_onnx_voices.py --model export/rangsiman-tts-commercial --out $R/onnx80 \
  --sents thai_test/sentences_80.txt --speed 1.0 --phonemes
