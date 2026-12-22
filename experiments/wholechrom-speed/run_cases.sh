#!/usr/bin/env bash
# run_cases.sh REPO OUTDIR GPU_ORDER NAME CASE... : wcs_bench.py run (profiled, skip existing) after a guarded GPU pick.
set -uo pipefail
. "$(dirname "$0")/env.sh"
R=$1; O=$2; ORD=$3; N=$4; shift 4
GPU=$(NEED_GB=${NEED_GB:-40} $H/gpu_pick.sh $ORD 2>> $S/logs/gpucheck.txt) || exit 1
echo "$(date +%m-%d_%H:%M:%S) start $N gpu$GPU $R" >> $S/status.txt
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv >> $S/logs/$N.gpus.txt
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${T:-8} taskset -c ${CORES:-0-11} \
  $PY -W ignore $H/wcs_bench.py run --repo $R --out $O --profile --skip-existing ${EXTRA:-} "$@" >> $S/logs/$N.log 2>&1
rc=$?
echo "$(date +%m-%d_%H:%M:%S) end $N rc=$rc" >> $S/status.txt
[ $rc = 0 ] && touch $S/logs/$N.done
