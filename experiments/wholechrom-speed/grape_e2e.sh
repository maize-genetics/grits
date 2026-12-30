#!/usr/bin/env bash
# Grape hand-off end to end on this branch (run_grits_grape.sh, recommended default MODEL=grape61_v2wgs, GPU) on the two
# reference amplicon samples; alignments reused by symlink; prints the md5 line to compare with EXACT_PARAMETERS.md s.8.
. "$(dirname "$0")/env.sh"; set -uo pipefail
G=$W/grape; R=$G/run_guide_test_1218; T=$S/grape_e2e; mkdir -p $T
export ACCEPT_ALIGNMENT=1   # the linked alignments have no recorded settings
export PYTHON=$PY RB3=/workdir/zrm22/HackathonJun2026/ropebwt_refMap/ropebwt3-phg/.claude/worktrees/develop-build/ropebwt3
export INDEX_DIR=$G/Vitis_subset_index GRAPE_V2_CKPT=$G/models/checkpoints/grape-v2wgs-stage2/last.ckpt THREADS=4
for x in "hp1 sim00001" "y52 sim00002"; do set -- $x
  mkdir -p $T/$1/$2/align; for f in $R/old/$1/$2/align/*; do ln -sfn $f $T/$1/$2/align/; done
  GPU_ID=$(NEED_GB=10 $H/gpu_pick.sh ${GPUS:-0} 2>> $S/logs/gpucheck.txt) || exit 1; export GPU_ID
  env GRITS_REPO=$NEW HELPERS=$NEW/experiments/grape-training-set/exact_settings OUT=$T/$1 SAMPLE=$2 READS=none \
     MODEL=grape61_v2wgs DEVICE=gpu taskset -c 12-15 bash $NEW/experiments/grape-training-set/exact_settings/run_grits_grape.sh \
     > $T/$1.log 2>&1
  echo "$2 rc=$? $(grep '^md5' $T/$1.log)"
done
