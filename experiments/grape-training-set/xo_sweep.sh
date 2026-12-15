#!/bin/bash
# Evaluate checkpoints for the switching-constraint work: in-panel validation (60) + pilot1 (real + sim F1s), GPU 1.
#   xo_sweep.sh TAG=CKPT [TAG=CKPT ...]      writes model_eval/TAG/{val_inpanel,pilot1}, then model_eval/TAG/SWEEP_DONE
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
E=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default; export LD_LIBRARY_PATH=$E/lib
O=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/model_eval
for arg in "$@"; do
  tag=${arg%%=*} ck=${arg#*=}
  $H/gpu1_free.sh || { echo "STOP: GPU 1 in use by another user before $tag"; exit 3; }
  $H/val_select.sh $tag $ck 1 || echo "val_select failed $tag"
  $H/gpu1_free.sh || { echo "STOP: GPU 1 in use by another user before $tag pilot1"; exit 3; }
  $E/bin/python $H/eval_pilot1.py $O/$tag/pilot1 --ckpt $ck --gpu 1 --jobs 8 > $O/$tag/pilot1.log 2>&1 || echo "pilot1 failed $tag"
  touch $O/$tag/SWEEP_DONE
done
