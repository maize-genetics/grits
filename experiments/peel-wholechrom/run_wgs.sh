#!/usr/bin/env bash
# Simulated whole-genome test individuals (fixed subset list), four arms, for one model; one worker per call.
#   run_wgs.sh MODEL LIST PART CORES
set -uo pipefail
. "$(dirname "$0")/env.sh"
M=$1; LIST=$2; PART=$3; CORES=$4; O=$DM/runs/$M/wgs/$PART; mkdir -p $O
[ -e $O/STARTED ] && exit 0; touch $O/STARTED
GPU=$(NEED_GB=25 $H/gpu_pick.sh ${GPU_ORDER:-1 0} 2>> $O/gpucheck.txt) || exit 1
echo "decode on GPU $GPU $(date)" >> $O/gpucheck.txt
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=3 taskset -c $CORES $PY $H/eval_wgs_modes.py $O $(cat $LIST) --ckpt ${CKPT[$M]} --repo $REPO --hapfactor --pool 16 >> $O/eval.log 2>&1 && touch $O/DONE
