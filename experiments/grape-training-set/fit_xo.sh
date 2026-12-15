#!/bin/bash
# Stage-2 decoder re-fits of grape-v1 with the crossover scale frozen: fit_xo.sh SCALE [SCALE ...]  (sequential, GPU 1)
# run name grape-v1c-xo<SCALE>-stage2, SEED=7, warm start grape-v1-stage1/A.ckpt, same flags as grape-v1 + --fix-xo-scale
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/models
for s in "$@"; do
  $H/gpu1_free.sh || { echo "STOP: GPU 1 in use by another user before fit $s"; exit 3; }
  name=grape-v1c-xo$s-stage2
  CUDA_VISIBLE_DEVICES=1 VAL100=1 SEED=7 $H/train_grape.sh stage2 $name inpanel $G/checkpoints/grape-v1-stage1/A.ckpt \
    --freeze-emission --fix-xo-scale $s > $G/logs/$name.log 2>&1 || echo "fit $s failed"
  touch $G/logs/$name.DONE
done
