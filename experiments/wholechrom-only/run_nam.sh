#!/usr/bin/env bash
# NAM GBS core set (5 families, 261 lanes; scratch/realrecal/nam_rows.tsv): OLD (parent branch default = per window +
# peel), WCP (whole chromosome + peel), WCN (whole chromosome, no peel); guarded GPU pick before each arm.
. "$(dirname "$0")/env.sh"; set -uo pipefail
L=$W/scratch/realrecal/nam_rows.tsv; O=$S/nam
for x in "OLD $OLD placedfix_hetdel_hs_peel" "WCP $NEW placedfix_hetdel_hs_peel" "WCN $NEW placedfix_hetdel_hs"; do set -- $x
  GPU=$(NEED_GB=20 $H/gpu_pick.sh ${GPUS:-0 1} 2>> $S/logs/gpucheck.txt) || exit 1
  echo "$(date +%m-%d_%H:%M:%S) start nam $1 gpu$GPU" >> $S/status.txt
  CK=$CK CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 $PY -W ignore $H/wo_decode.py nam \
    --repo $2 --arm $1 --preset $3 --lanes $L --out $O > $S/logs/nam_$1.log 2>&1
  echo "$(date +%m-%d_%H:%M:%S) end nam $1 rc=$?" >> $S/status.txt
done
touch $S/nam.done
