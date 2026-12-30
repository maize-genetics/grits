#!/usr/bin/env bash
# grape hand-off end-to-end test of run_grits_grape.sh on this branch, every remaining mode, + the removed grape61
# mode (must stop with the error), + C03 skim (~2-4x, 3.8 M rows) on this branch AND on the parent branch with the
# same default (same calls expected). Alignments reused by symlink from grape/run_guide_test_1218 (alignment code
# unchanged). Guarded GPU pick before every GPU launch.
. "$(dirname "$0")/env.sh"; set -uo pipefail
G=$W/grape; R=$G/run_guide_test_1218; T=$S/grape_e2e; mkdir -p $T
export ACCEPT_ALIGNMENT=1   # the linked alignments have no recorded settings
export PYTHON=$PY RB3=/workdir/zrm22/HackathonJun2026/ropebwt_refMap/ropebwt3-phg/.claude/worktrees/develop-build/ropebwt3
export INDEX_DIR=$G/Vitis_subset_index GRAPE_V2_CKPT=$G/models/checkpoints/grape-v2wgs-stage2/last.ckpt MAIZE_CKPT=$CK THREADS=4
PAR=Vvini-F235-hap1,Vvini-F235-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2,Hybrd-Y52212315-hap1,Hybrd-Y52212315-hap2
link(){ mkdir -p $1/$2/align; for f in $3/*; do ln -sfn $f $1/$2/align/; done; }
t(){ local s=$(date +%s); "$@"; echo "rc=$? elapsed $(( $(date +%s)-s )) s: $*"; }
pick(){ GPU_ID=$(NEED_GB=$1 $H/gpu_pick.sh 1 0 2>> $T/gpucheck.txt) || exit 1; export GPU_ID; echo "GPU $GPU_ID $(date)" >> $T/gpucheck.txt; }
for x in "hp1 sim00001" "y52 sim00002"; do set -- $x
  link $T/new/$1 $2 $R/old/$1/$2/align
  pick 10; t env GRITS_REPO=$NEW HELPERS=$NEW/experiments/grape-training-set/exact_settings OUT=$T/new/$1 SAMPLE=$2 READS=none \
     MODEL=grape61_v2wgs DEVICE=gpu taskset -c 20-23 bash $NEW/experiments/grape-training-set/exact_settings/run_grits_grape.sh
  t env GRITS_REPO=$NEW HELPERS=$NEW/experiments/grape-training-set/exact_settings OUT=$T/new/$1 SAMPLE=$2 READS=none \
     MODEL=maize_best25 CPU_THREADS=2 taskset -c 20-23 bash $NEW/experiments/grape-training-set/exact_settings/run_grits_grape.sh
  t env GRITS_REPO=$NEW HELPERS=$NEW/experiments/grape-training-set/exact_settings OUT=$T/new/$1 SAMPLE=$2 READS=none \
     MODEL=grape61 bash $NEW/experiments/grape-training-set/exact_settings/run_grits_grape.sh > $T/grape61_$1.txt 2>&1
  echo "grape61 rc=$?" >> $T/grape61_$1.txt
done
t env GRITS_REPO=$NEW HELPERS=$NEW/experiments/grape-training-set/exact_settings OUT=$T/new/y52 SAMPLE=sim00002 READS=none \
   MODEL=maize_parents PARENTS=$PAR CPU_THREADS=2 taskset -c 20-23 bash $NEW/experiments/grape-training-set/exact_settings/run_grits_grape.sh
# C03 skim: this branch vs the parent branch, same default settings (parent: --decode wholechrom --no-peel --factorised)
for b in ${C03_BRANCHES:-new old}; do
  link $T/c03_$b C03 $R/wgs/C03/align
  RP=$NEW; [ $b = old ] && RP=$OLD
  pick 40; t env GRITS_REPO=$RP HELPERS=$RP/experiments/grape-training-set/exact_settings OUT=$T/c03_$b SAMPLE=C03 READS=none \
     MODEL=grape61_v2wgs DEVICE=gpu taskset -c 20-23 bash $RP/experiments/grape-training-set/exact_settings/run_grits_grape.sh
done
touch $T/DONE
