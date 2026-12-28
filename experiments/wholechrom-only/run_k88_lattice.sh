#!/usr/bin/env bash
# K=88 factorised-vs-lattice check: full pair lattice (WCPL) on 2 rows at 0.1x (one hybrid + one inbred), compared
# with the WCP decodes of run_k88.sh
. "$(dirname "$0")/env.sh"; set -uo pipefail
GPU=$(NEED_GB=40 $H/gpu_pick.sh ${GPUS:-1 0} 2>> $S/logs/gpucheck.txt) || exit 1
echo "$(date +%m-%d_%H:%M:%S) start k88 WCPL 0.1 gpu$GPU" >> $S/status.txt
CK=$CK CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 $PY -W ignore $H/wo_decode.py k88 \
  --repo $NEW --arm WCPL --preset placedfix_hetdel_hs_peel --depth 0.1 --out $S/k88 --batch 128 --lattice \
  --keys eval__OUT-HYB__Tx303xA188__0.1x eval__OUT-INBRED__A188__0.1x >> $S/logs/k88_WCPL_0.1.log 2>&1
echo "$(date +%m-%d_%H:%M:%S) end k88 WCPL 0.1 rc=$?" >> $S/status.txt
