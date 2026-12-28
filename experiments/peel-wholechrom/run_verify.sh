#!/usr/bin/env bash
# Exactness + speed check of the factorised decode on grape (K=61): every arm decoded with the full pair lattice
# (full/) and the factorised decode (factor/), same GPU, one after the other. Also the post-merge default-path
# identity check (full/ vs the pre-change code's outputs is done separately). Model = new amplicon+WGS model.
set -uo pipefail
. "$(dirname "$0")/env.sh"
V=$DM/runs/verify_factor; CK=${CKPT[v2wgs]}
GPU=$(NEED_GB=25 $H/gpu_pick.sh 0 1 2>> $V/gpucheck.txt) || exit 1
echo "verify on GPU $GPU $(date)" >> $V/gpucheck.txt
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
for mode in full factor; do f=""; [ $mode = factor ] && f=--hapfactor
  taskset -c 0-3 $PY $H/decode_modes.py $REPO $CK $V/amp_$mode $V/list.tsv --map-calls $f > $V/amp_$mode.log 2>&1 || echo "FAILED amp $mode" >> $V/failures.txt
  taskset -c 0-3 $PY $H/eval_wgs_modes.py $V/wgs_$mode $(cat $V/wgs_list.txt) --ckpt $CK --repo $REPO --save-calls $f > $V/wgs_$mode.log 2>&1 || echo "FAILED wgs $mode" >> $V/failures.txt
done
touch $V/DONE
