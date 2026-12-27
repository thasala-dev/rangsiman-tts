#!/usr/bin/env bash
# One night: score the teacher clips with Whisper medium, then continue training on the clearest ones until 05:50.
#   docker exec -d -w /work rangsiman-moss bash kokoro_th/night_clear.sh
# Stop early: touch kokoro_th/runs/clear/STOP (a checkpoint is saved first).
set -u
cd /work; PY="rts/venv/bin/python -W ignore"; OUT=kokoro_th/runs/clear; D=kokoro_th/data; FROM=${FROM:-kokoro_th/runs/trial/last.pt}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TZ=Asia/Bangkok
log() { echo "$(date '+%F %T') $*" >> kokoro_th/night.log; }
trap 'log "clear run ended"' EXIT
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
mkdir -p $OUT; rm -f $OUT/STOP
# the server is shared: give way (checkpoint, then stop) when the machine itself runs low
( while sleep 10; do [ "$(avail)" -lt 4 ] && { log "only $(avail) GB left on the server, stopping"; touch $OUT/STOP; break; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; log "clear run ended"' EXIT
end=$(date -d "today 06:00" +%s); [ "$end" -le "$(date +%s)" ] && end=$(date -d "tomorrow 06:00" +%s); stop=$((end - 600))
log "clear run up, until $(date -d @$stop +%T)"
if ! grep -q "scored all" kokoro_th/score.log 2>/dev/null; then
  timeout $((stop - $(date +%s))) $PY kokoro_th/score_teacher.py --data $D > kokoro_th/score.log 2>&1 || { log "scoring FAILED"; exit 1; }
fi
log "$(grep 'CER <= 0.03' kokoro_th/score.log)"
# batch 7 needs about 10 GB; the free memory at the start says little, the other services grow into it
ITEMS=${ITEMS:-7} CAP=${CAP:-11}
log "$(avail) GB available, batch $ITEMS"
[ -f $OUT/last.pt ] || cp $FROM $OUT/last.pt
for try in 1 2 3; do
  log "clear training start (try $try)"
  timeout $((end - $(date +%s))) $PY kokoro_th/train.py --data $D --out $OUT --max-cer ${MAX_CER:-0.03} --steps 300000 --frames ${FRAMES:-3500} \
    --max-items $ITEMS --gpu-gb $CAP --deadline-epoch $stop >> $OUT/train.log 2>&1 && break
  log "training exited with an error"; [ -f $OUT/STOP ] && break; sleep 60; [ "$(date +%s)" -ge "$stop" ] && break
done
log "$(tail -1 $OUT/train.log)"
