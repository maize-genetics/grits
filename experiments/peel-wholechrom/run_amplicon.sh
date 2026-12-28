#!/usr/bin/env bash
# Amplicon items for one model (v2wgs | v1), four arms: the two simulated rhAmpSeq families (40), the 100 in-panel test
# individuals (all 61 founders), the pilot1 progeny (32 real + 19 simulated libraries; parents-only and all-61).
# Inputs are the existing model-independent prepared matrices. GPU via gpu_pick.sh before launch. CPU: taskset CORES.
#   run_amplicon.sh MODEL CORES
set -uo pipefail
. "$(dirname "$0")/env.sh"
M=$1; CORES=${2:-0-2}; O=$DM/runs/$M/amplicon; mkdir -p $O
L=$O/list.tsv; : > $L
while read fam s; do printf "simfam/$fam/$s\t$G/model_eval/sim_rhampseq/grape-v2wgs/$fam/$s\n" >> $L; done < $G/simulated_rhampSeq_results/tasks.txt
for g in $(cat $G/model_eval/test_inpanel100.txt); do b=$(basename $g); printf "inpanel/all/$b\t$G/model_eval/prep_inpanel/all/$b\n" >> $L; done
while read k nm s; do
  for p in "parents4 $G/pilot1_batch2/$k/parents4/$nm" "all61 $G/model_eval/prep_pilot1/$k/all61/$nm"; do set -- $p
    [ -e $2/windowed.npy ] && printf "pilot1/$k/$1/$nm\t$2\n" >> $L; done
done < $G/pilot1_batch2/samples.tsv
GPU=$(NEED_GB=15 $H/gpu_pick.sh 0 1 2>> $O/gpucheck.txt) || exit 1
echo "decode on GPU $GPU $(date)" >> $O/gpucheck.txt
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=3 taskset -c $CORES $PY $H/decode_modes.py $REPO ${CKPT[$M]} $O $L --map-calls --hapfactor > $O/decode.log 2>&1 || { echo FAILED decode; exit 1; }
OMP_NUM_THREADS=3 taskset -c $CORES $PY $H/score_amplicon.py $O > $O/score.log 2>&1
touch $O/DONE
