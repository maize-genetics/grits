#!/usr/bin/env bash
# Whole-chromosome decode (no peel, factorised, pooled 16) with vs without xo_gap=77563 on all 250 simulated
# whole-genome test individuals, 4 workers (2 cores each, cores 0-7), guarded GPU pick before each launch.
set -uo pipefail
. "$(dirname "$0")/env.sh"
O=$DM/runs/v2wgs/wgs_xogap
for i in 0 1 2 3; do
  P=$O/part$i; mkdir -p $P
  GPU=$(NEED_GB=15 $H/gpu_pick.sh 0 1 2>> $P/gpucheck.txt) || exit 1
  echo "part$i on GPU $GPU $(date)" | tee -a $P/gpucheck.txt
  ( CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 taskset -c $((2*i))-$((2*i+1)) $PY $H/eval_wgs_modes.py $P $(cat $O/list$i.txt) \
      --ckpt ${CKPT[v2wgs]} --repo $REPO --arms wc,wcgap --hapfactor --pool 16 >> $P/eval.log 2>&1 && touch $P/DONE ) &
  echo $! > $P/pid
  sleep 90
done
wait
touch $O/ALL.DONE
