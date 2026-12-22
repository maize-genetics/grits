#!/usr/bin/env bash
# grape timing + factorised-vs-lattice identity (wo_timing.py): amplicon samples (both) and the C03 skim sample.
#   [WAIT_FOR=file] [ONLY="amp_hp1 amp_y52"] run_timing_grape.sh
. "$(dirname "$0")/env.sh"
GC=$W/grape/models/checkpoints/grape-v2wgs-stage2/last.ckpt; T=$S/grape_e2e
[ -n "${WAIT_FOR:-}" ] && until [ -e "$WAIT_FOR" ]; do sleep 30; done
declare -A D=([amp_hp1]=$T/new/hp1/sim00001/grape61_v2wgs/sim00001 [amp_y52]=$T/new/y52/sim00002/grape61_v2wgs/sim00002
              [wgs_C03]=$T/c03_new/C03/grape61_v2wgs/C03)
for n in ${ONLY:-amp_hp1 amp_y52 wgs_C03}; do
  GPU=$(NEED_GB=30 $H/gpu_pick.sh 0 1 2>> $S/logs/gpucheck.txt) || exit 1
  echo "$(date +%m-%d_%H:%M:%S) start timing grape $n gpu$GPU" >> $S/status.txt
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -W ignore $H/wo_timing.py --ckpt $GC --dir ${D[$n]} \
    --repeat 1 --lattice-too --out $W/results/wholechrom_only/timing_grape_$n.json > $S/logs/timing_grape_$n.log 2>&1
  echo "$(date +%m-%d_%H:%M:%S) end timing grape $n rc=$?" >> $S/status.txt
done
