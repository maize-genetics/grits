#!/usr/bin/env bash
# F05 split halves A/B at 0.2x 1x 4x 16x: arm wcgap (whole chromosome, no peel, factorised, xo_gap 77563), same inputs
# and settings as run_splithalf.sh otherwise; starts after the simulated xo_gap run (8-core limit). GPU pick per decode.
set -uo pipefail
. "$(dirname "$0")/env.sh"
O=$DM/runs/v2wgs/splithalf
until [ -e $DM/runs/v2wgs/wgs_xogap/ALL.DONE ]; do sleep 60; done
for x in d0.2 d1 d4 d16; do for HF in A B; do t=${HF}_$x
  [ -e $O/$t.wcgap.DONE ] && continue
  need=15; [ $x = d16 ] && need=40; [ $x = d4 ] && need=25
  GPU=$(NEED_GB=$need $H/gpu_pick.sh 0 1 2>> $O/$t.wcgap.gpucheck.txt) || exit 1
  echo "decode $t wcgap on GPU $GPU $(date)" >> $O/$t.wcgap.gpucheck.txt
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 taskset -c 0-7 $PY $H/decode_modes.py $REPO ${CKPT[v2wgs]} $O $O/$t.list --arms wcgap --bed --batch 32 --hapfactor > $O/$t.wcgap.log 2>&1 && touch $O/$t.wcgap.DONE
done; done
S=$O/layout/F05
for d in $O/wcgap/[AB]_d*; do t=$(basename $d); mkdir -p $S/runs/$t; ln -sfn $d $S/runs/$t/wcgap; done
$PY $H/analyze_splithalf.py $S $G/pilot2_results/depth_splithalf/inputs/F05 $G/model_eval/wgs_splithalf/founders_all61.tsv \
  $O/results_xogap.tsv --arms wc,wcgap --no-evidence > $O/analyze_xogap.log 2>&1
touch $O/XOGAP.ALLDONE
