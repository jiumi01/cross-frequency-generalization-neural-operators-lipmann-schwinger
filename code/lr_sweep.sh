#!/usr/bin/env bash
# R3-M3 learning-rate sweep at the delivered 55-epoch protocol.
#
# Why: reviewer 3 (M3) asked for the FNO to be tuned on schedule length,
# learning rate, width and normalization, and for the in-band floor it reaches
# to be reported.  Width (64), normalization (none) and schedule length
# (300 epochs) are already reported; the learning rate was the one axis never
# swept, and it is the axis a reviewer reads as "the baseline may simply be
# badly optimized".  The lr=1e-3 rung already exists as main_fno_a025_s0..s2,
# so only the two off-default rungs are trained here, with the same seeds, the
# same data draw and the same 55-epoch budget.  One changed variable per arm.
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY="/c/Users/up/miniconda3/envs/wirenet/python.exe"
DATA="$PWD/data/train_a025"
LOG=results/_lr_sweep.log
: > "$LOG"

for LR in 3e-4 3e-3; do
  for S in 0 1 2; do
    NAME="lrsweep_a025_lr${LR/./}_s${S}"
    if [ -f "runs/$NAME/result.json" ]; then
      echo "[lr] skip $NAME (done)" | tee -a "$LOG"
      continue
    fi
    echo "[lr] start $NAME $(date +%H:%M:%S)" | tee -a "$LOG"
    $PY code/train.py --name "$NAME" --model fno --data "$DATA" \
        --epochs 55 --batch 64 --lr "$LR" --width 40 --modes 20 --layers 4 \
        --proj 128 --norm layer --n-train 12288 --val-frac 0.1 --seed "$S" \
        >> "$LOG" 2>&1
    echo "[lr] end   $NAME rc=$? $(date +%H:%M:%S)" | tee -a "$LOG"
  done
done
echo "[lr] ALL DONE $(date +%F' '%H:%M:%S)" | tee -a "$LOG"
