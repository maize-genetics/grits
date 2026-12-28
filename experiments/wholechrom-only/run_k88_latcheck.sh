#!/usr/bin/env bash
. "$(dirname "$0")/env.sh"
GPU=$(NEED_GB=40 $H/gpu_pick.sh 1 0 2>> $S/logs/gpucheck.txt) || exit 1
echo "$(date +%m-%d_%H:%M:%S) start k88 latcheck gpu$GPU" >> $S/status.txt
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 $PY -W ignore $H/wo_k88_latcheck.py --depth 0.1 \
  --keys eval__OUT-HYB__Tx303xA188__0.1x eval__IDX-HYB__B73xOh43__0.1x eval__MIX-HYB__Oh43xA188__0.1x eval__OUT-INBRED__A188__0.1x \
  --out $W/results/wholechrom_only/k88_latcheck.tsv > $S/logs/k88_latcheck.log 2>&1
echo "$(date +%m-%d_%H:%M:%S) end k88 latcheck rc=$?" >> $S/status.txt
