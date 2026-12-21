#!/usr/bin/env bash
# 88-founder panel (restricted-decode lo88 rows, oracle route): WCP / WCN on this branch, all 21 rows at 0.1x and a
# fixed 1x subset of one row per class (K=88 whole-chromosome hybrid decodes take 10-30 min each at 1x).
# OLD = the stored A1base decodes of scratch/restrict88 (per-window factorised decode + peel, same rows and route).
. "$(dirname "$0")/env.sh"; set -uo pipefail
O=$S/k88
K1="eval__IDX-HYB__B73xOh43__1.0x eval__IDX-INBRED__B73__1.0x eval__MIX-HYB__Oh43xA188__1.0x eval__OUT-HYB__Tx303xA188__1.0x eval__OUT-INBRED__A188__1.0x"
for x in "WCP placedfix_hetdel_hs_peel 0.1" "WCN placedfix_hetdel_hs 0.1" "WCP placedfix_hetdel_hs_peel 1.0" "WCN placedfix_hetdel_hs 1.0"; do set -- $x
  KEYS=(); [ $3 = 1.0 ] && KEYS=(--keys $K1)
  GPU=$(NEED_GB=${NEED:-45} $H/gpu_pick.sh ${GPUS:-1 0} 2>> $S/logs/gpucheck.txt) || exit 1
  echo "$(date +%m-%d_%H:%M:%S) start k88 $1 $3 gpu$GPU" >> $S/status.txt
  CK=$CK CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 $PY -W ignore $H/wo_decode.py k88 \
    --repo $NEW --arm $1 --preset $2 --depth $3 --out $O --batch 128 "${KEYS[@]}" >> $S/logs/k88_$1_$3.log 2>&1
  echo "$(date +%m-%d_%H:%M:%S) end k88 $1 $3 rc=$?" >> $S/status.txt
done
touch $S/k88.done
