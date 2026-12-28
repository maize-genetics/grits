#!/bin/bash
# Grape (Vitis, K=61, rhAmpSeq amplicon) GRITS training, maize v6cfullfe recipe adapted.
#   train_grape.sh stage1 RUN_NAME VARIANT WARM_CKPT [extra args]
#   train_grape.sh stage2 RUN_NAME VARIANT WARM_CKPT [extra args]     (decoder fit: CRF scalars only)
# VARIANT = inpanel | heldout30 (data from prep_train_data.py, G=24, train + validation file as val split).
# Mirror-copy rows are left out of the loss (--row-mask <data>.orig.npy). GPU: CUDA_VISIBLE_DEVICES from caller.
set -euo pipefail
stage=$1 name=$2 var=$3 warm=$4; shift 4
WT=$(cd "$(dirname "$0")/../.." && pwd)
E=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default
export LD_LIBRARY_PATH=$E/lib PYTHONPATH=$WT/src
G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/models
DATA=$G/_data/grape_${var}_trval_G24.npy
# validation = the first 249 validation-file individuals (stage 1); stage 2 (CRF validation ~1.6 batches/s at batch 4)
# uses the first 100 (VAL100=1): --val-frac 100.5/5250, --test-frac 150.5/5250 -> train 5000, val 100, unused 150
if [ "${VAL100:-0}" = 1 ]; then SPLIT="--val-frac 0.0191428571 --test-frac 0.0286666667"
else SPLIT="--val-frac 0.0475238095 --test-frac 0.0002857143"; fi
BASE="--data $DATA --workdir $G --num-parents 61 --windows-per-individual 24 --legacy-tail-split $SPLIT
 --time-local-emis --homo-penalty 3.0 --spike-skip --founder-affinity --precision bf16-mixed --tie-aware-loss --pair-emission mixture
 --het-prior off --gate-target support --aff-source reads --emission likelihood --no-distance --extra-heads --no-null
 --row-mask ${DATA%.npy}.orig.npy --num-workers 6"
cd $WT
# SEED=n: pl.seed_everything(n) before training (which windows stage 2 sees); default: unseeded shuffle
TRAIN="src/python/crf/train_diploid_indel.py"
if [ -n "${SEED:-}" ]; then
  printf 'import sys, runpy, pytorch_lightning as pl\npl.seed_everything(%s)\nsys.argv[0] = "%s"\nrunpy.run_path("%s", run_name="__main__")\n' $SEED $TRAIN $TRAIN > $G/logs/seed_wrap_$name.py
  TRAIN=$G/logs/seed_wrap_$name.py
fi
if [ $stage = stage1 ]; then
  exec $E/bin/python $TRAIN $BASE --run-name $name --supervised-heads stage1 --batch-size 64 \
    --max-epochs 15 --patience 3 --warmup-steps 500 --warm-start-ckpt $warm "$@"
else
  exec $E/bin/python $TRAIN $BASE --run-name $name --supervised-heads stage2 --batch-size 4 \
    --max-epochs 1 --limit-train-batches 0.05 --warmup-steps 100 --lr 1e-2 --warm-start-ckpt $warm "$@"
fi
