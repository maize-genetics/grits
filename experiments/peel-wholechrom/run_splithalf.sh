#!/usr/bin/env bash
# Real deep vine F05 split-half (paired-aligned inputs; all 61 founders), one half (A|B), depths 0.2x 1x 4x 16x, four
# arms, for one model. Prepared inputs reused from model_eval/wgs_splithalf/prep_all61. GPU picked before EACH depth.
#   run_splithalf.sh MODEL HALF CORES [DEPTHS]
set -uo pipefail
. "$(dirname "$0")/env.sh"
M=$1; HF=$2; CORES=$3; DEPTHS=${4:-d0.2 d1 d4 d16}; O=$DM/runs/$M/splithalf; mkdir -p $O
for x in $DEPTHS; do t=${HF}_$x
  [ -e $O/$t.DONE ] && continue
  printf "$t\t$G/model_eval/wgs_splithalf/prep_all61/$t\n" > $O/$t.list
  need=15; [ $x = d16 ] && need=40; [ $x = d4 ] && need=25
  GPU=$(NEED_GB=$need $H/gpu_pick.sh 1 0 2>> $O/$t.gpucheck.txt) || exit 1
  echo "decode $t on GPU $GPU $(date)" >> $O/$t.gpucheck.txt
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=3 DECODE_BATCH=32 taskset -c $CORES $PY $H/decode_modes.py $REPO ${CKPT[$M]} $O $O/$t.list --bed --batch 32 --hapfactor > $O/$t.log 2>&1 && touch $O/$t.DONE
done
touch $O/$HF.ALLDONE
