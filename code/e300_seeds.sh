#!/usr/bin/env bash
# R3-M3, second half: the 300-epoch schedule arm at three seeds.
#
# The revision reports one 300-epoch run (0.088 against 0.092) and says in the
# text that a single seed is not read as a seed-level floor shift.  A reviewer
# can reasonably answer "then run the seeds".  Only seeds 1 and 2 are missing:
# seed 0 exists as runs/tune300_a025_s0 (and rb_fno_a025_e300, the same spec
# re-run as a reproducibility check).  Same data draw, same protocol, one
# changed variable against main_fno_a025_s*, which is the epoch budget.
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY="/c/Users/up/miniconda3/envs/wirenet/python.exe"
DATA="$PWD/data/train_a025"
LOG=results/_e300_seeds.log
: > "$LOG"

for S in 1 2; do
  NAME="tune300_a025_s${S}"
  if [ -f "runs/$NAME/result.json" ]; then
    echo "[e300] skip $NAME (done)" | tee -a "$LOG"
    continue
  fi
  echo "[e300] start $NAME $(date +%H:%M:%S)" | tee -a "$LOG"
  $PY code/train.py --name "$NAME" --model fno --data "$DATA" \
      --epochs 300 --batch 64 --lr 1e-3 --width 40 --modes 20 --layers 4 \
      --proj 128 --norm layer --n-train 12288 --val-frac 0.1 --seed "$S" \
      >> "$LOG" 2>&1
  echo "[e300] end   $NAME rc=$? $(date +%H:%M:%S)" | tee -a "$LOG"
done
echo "[e300] ALL DONE $(date +%F' '%H:%M:%S)" | tee -a "$LOG"
