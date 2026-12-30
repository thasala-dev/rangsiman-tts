#!/usr/bin/env bash
# One night (22:00-05:50) of training on the corrected labels with the pitch-shape losses, then CPU scoring.
#   docker exec -d -w /work rangsiman-moss bash kokoro_th/night_tone.sh
# Stop early: touch kokoro_th/runs/tone/STOP (a checkpoint is saved first).
set -u
cd /work; PY="nice -n 5 rts/venv/bin/python -W ignore"; OUT=kokoro_th/runs/tone; D=kokoro_th/data2; R=kokoro_th/runs/clear
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TZ=Asia/Bangkok
log() { echo "$(date '+%F %T') $*" >> kokoro_th/night.log; }
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
exec 9> kokoro_th/night_tone.lock; flock -n 9 || { log "tone run already waiting"; exit 1; }
mkdir -p $OUT; rm -f $OUT/STOP
h=$((10#$(date +%H)))
if [ "$h" -ge 6 ] && [ "$h" -lt 22 ]; then log "tone run waits for 22:00"; sleep $(( $(date -d "today 22:00" +%s) - $(date +%s) )); fi
[ -f $OUT/STOP ] && { log "tone run cancelled"; exit 0; }
end=$(date -d "today 06:00" +%s); [ "$end" -le "$(date +%s)" ] && end=$(date -d "tomorrow 06:00" +%s); stop=$((end - 600))
# the server is shared: give way (checkpoint, then stop) when the machine itself runs low
( exec 9>&-; while sleep 10; do [ "$(avail)" -lt 4 ] && { log "only $(avail) GB left on the server, stopping"; touch $OUT/STOP; break; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; log "tone run ended"' EXIT
log "tone run up, until $(date -d @$stop +%T), $(avail) GB available"
for try in 1 2 3; do
  log "tone training start (try $try)"
  timeout $((end - $(date +%s))) $PY kokoro_th/train_tone.py --data $D --out $OUT --max-cer ${MAX_CER:-0} --init $R/ema_56000.pt --init-disc $R/last.pt \
    --lr 6e-5 --half-life 20000 --w-tone 1 --adv-start 0 --steps 300000 --frames 3500 --max-items ${ITEMS:-7} --gpu-gb ${CAP:-13} --deadline-epoch $stop >> $OUT/train.log 2>&1 && break
  log "training exited with an error"; [ -f $OUT/STOP ] && break; sleep 60; [ "$(date +%s)" -ge "$stop" ] && break
done
kill $GUARD 2>/dev/null
# the last weights and the best ones of the night, all voices at the released pace, scored as on the website
last=$(ls $OUT/ema_*.pt 2>/dev/null | sed 's/.*ema_//;s/.pt//' | sort -n | tail -1)
best=$(grep -h '"eval"' $OUT/log.jsonl | rts/venv/bin/python -c 'import sys,json; r=[json.loads(l) for l in sys.stdin]; print(min(r,key=lambda x:x["eval"]["cer69"])["step"] if r else "")')
for s in $(printf '%s\n' $last $best | sort -un); do
  nice -n 15 $PY kokoro_th/synth_all.py $OUT/ema_$s.pt $OUT/all_$s 0.87 > $OUT/fw_$s.txt 2>&1 && nice -n 15 $PY kokoro_th/rescore.py $OUT/all_$s --procs 4 >> $OUT/fw_$s.txt 2>&1
  log "$s $(grep cer69 $OUT/fw_$s.txt)"
done
