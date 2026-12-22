#!/usr/bin/env bash
# run_maize_arm.sh ARM DEPTH : one decode arm of the maize simulated evaluation corpus (all 40 rows of a depth,
# scopes idx mix out) via fast_eval_ckpt.py, guarded GPU pick first. Tags wo<ARM>_{01,1x}.
#   OLD    parent branch (peel-wc-wt, f0662cb): released default = per-window decode + peel (preset placedfix_hetdel_hs_peel)
#   WCP    this branch: whole chromosome + peel (preset placedfix_hetdel_hs_peel), factorised (default)
#   WCN    this branch: whole chromosome, no peel (preset placedfix_hetdel_hs), factorised (default)
#   WCPL   this branch: whole chromosome + peel, full pair lattice (factorised-vs-lattice check)
set -uo pipefail
. "$(dirname "$0")/env.sh"
ARM=$1; D=$2; SUF=01; [ "$D" = 1.0 ] && SUF=1x
TAG=wo${ARM}_${SUF}; LOG=$TAG${LOGSUF:-}
case $ARM in
  OLD)  R=$OLD; X=(--preset placedfix_hetdel_hs_peel);;
  WCP)  R=$NEW; X=(--preset placedfix_hetdel_hs_peel);;
  WCN)  R=$NEW; X=(--preset placedfix_hetdel_hs);;
  WCPL) R=$NEW; X=(--preset placedfix_hetdel_hs_peel --hap-decode lattice);;
esac
GPU=$(NEED_GB=${NEED_GB:-35} $H/gpu_pick.sh ${GPUS:-0 1} 2>> $S/logs/gpucheck.txt) || exit 1
echo "$(date +%m-%d_%H:%M:%S) start $LOG gpu$GPU ${SCOPE:-}" >> $S/status.txt
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${T:-2} taskset -c ${CORES:-0-23} \
  $PY -W ignore $R/experiments/simval-corpus/scripts/fast_eval_ckpt.py --tag $TAG --ckpt $CK --scope ${SCOPE:-idx mix out} ${EXTRA:-} \
  --route --knockout homoroute --depth $D --input-glob scratch/editmatch/model_eval_E/rows_$D --score-workers ${SW:-2} \
  "${X[@]}" > $S/logs/$LOG.log 2>&1
rc=$?
echo "$(date +%m-%d_%H:%M:%S) end $LOG rc=$rc" >> $S/status.txt
[ $rc = 0 ] && touch $S/logs/$LOG.done
