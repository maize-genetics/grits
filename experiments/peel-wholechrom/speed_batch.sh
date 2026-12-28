#!/usr/bin/env bash
# Speed / GPU memory of the factorised decode vs window batch size (F05 half A at 4x and 16x, all 61 founders,
# arms window and window+peel; whole-chromosome arms do not depend on the batch size of the decode). One GPU job.
set -uo pipefail
. "$(dirname "$0")/env.sh"
O=$DM/runs/speed_batch; mkdir -p $O
GPU=$(NEED_GB=60 $H/gpu_pick.sh 0 1 2>> $O/gpucheck.txt) || exit 1
echo "speed on GPU $GPU $(date)" >> $O/gpucheck.txt
for t in A_d4 A_d16; do for b in 32 64 128 256; do
  printf "$t\t$G/model_eval/wgs_splithalf/prep_all61/$t\n" > $O/$t.list
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=3 taskset -c 0-2 $PY $H/decode_modes.py $REPO ${CKPT[v2wgs]} $O/b$b $O/$t.list \
    --arms win,winpeel --batch $b --hapfactor > $O/b$b.$t.log 2>&1 || echo "FAILED $t $b" >> $O/failures.txt
done; done
touch $O/DONE
