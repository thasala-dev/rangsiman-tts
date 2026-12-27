#!/usr/bin/env bash
# Trial training inside the nightly window (Asia/Bangkok). Run in the container, detached:
#   docker exec -d -w /work rangsiman-moss bash kokoro_th/night.sh
# Stop: touch kokoro_th/runs/trial/STOP (saves a checkpoint first) and kokoro_th/NO_SCHEDULE (ends this scheduler).
set -u
cd /work; PY="rts/venv/bin/python -W ignore"; OUT=kokoro_th/runs/trial; D=kokoro_th/data
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TZ=Asia/Bangkok
START_H=${START_H:-22}; END_H=${END_H:-6}; NIGHTS=${NIGHTS:-1}
mkdir -p $OUT; log() { echo "$(date '+%F %T') $*" >> kokoro_th/night.log; }
trap 'log "scheduler ended"' EXIT
log "scheduler up, window $START_H:00-$END_H:00, nights $NIGHTS"
for night in $(seq 1 "$NIGHTS"); do
  while h=$(date +%-H); [ "$h" -lt "$START_H" ] && [ "$h" -ge "$END_H" ]; do
    [ -f kokoro_th/NO_SCHEDULE ] && { log "NO_SCHEDULE"; exit 0; }
    sleep 60
  done
  end=$(date -d "today $END_H:00" +%s); [ "$end" -le "$(date +%s)" ] && end=$(date -d "tomorrow $END_H:00" +%s)
  stop=$((end - 600))  # the last evaluation needs a few minutes before the window closes
  if [ ! -f $D/durations.json ]; then
    log "aligner start"
    timeout $((stop - $(date +%s))) $PY kokoro_th/align.py --data $D --ctc 6000 --ce 1500 --gpu-gb 10 > kokoro_th/align.log 2>&1 || { log "aligner FAILED"; exit 1; }
    log "aligner done $(cat $D/align_report.json)"
  fi
  $PY - <<PYEOF || { log "alignment below the quality gate, training not started"; exit 1; }
import json, sys
r = json.load(open("$D/align_report.json"))
sys.exit(not (r["val_token_error"] < 0.30 and r["pause_db"] < r["speech_db"] - 15 and r["one_frame_share"] < 0.30))
PYEOF
  rm -f $OUT/STOP
  for try in 1 2 3; do
    log "training start (try $try)"
    timeout $((end - $(date +%s))) $PY kokoro_th/train.py --data $D --out $OUT --deadline-epoch $stop >> $OUT/train.log 2>&1 && break
    log "training exited with an error, see train.log"; sleep 60
    [ "$(date +%s)" -ge "$stop" ] && break
  done
  log "night $night over: $(tail -1 $OUT/train.log)"
  while h=$(date +%-H); [ "$night" -lt "$NIGHTS" ] && { [ "$h" -ge "$START_H" ] || [ "$h" -lt "$END_H" ]; }; do sleep 60; done
done
