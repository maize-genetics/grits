#!/bin/bash
# Full evaluation of one checkpoint: test split in-panel (100 individuals) + hidden accession (75) + pilot1 (52).
#   eval_all.sh TAG CKPT GPU [maize]       maize: 25-founder select-down (chrom) with the realdata-wt decode repo
set -euo pipefail
tag=$1 ck=$2 gpu=$3 kind=${4:-grape}
H=$(cd "$(dirname "$0")" && pwd)
E=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default; export LD_LIBRARY_PATH=$E/lib
O=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/model_eval
if [ $kind = maize ]; then modes=chrom,parents; broad=chrom; repo=/local/workdir/zrm22/HackathonJun2026/grits_workdir/realdata-wt
else modes=all,parents; broad=all61; repo=$(cd $H/../.. && pwd); fi
mkdir -p $O/$tag
$E/bin/python $H/eval_k61.py $O/$tag/test_inpanel $(cat $O/test_inpanel100.txt) --ckpt $ck --repo $repo --modes $modes \
  --unpacked $O/unpacked_inpanel --prep $O/prep_inpanel --gpu $gpu > $O/$tag/test_inpanel.log 2>&1
$E/bin/python $H/eval_k61.py $O/$tag/test_hidden $(cat $O/test_hidden75.txt) --ckpt $ck --repo $repo --modes $modes \
  --matrix matrix_heldout.npz --unpacked $O/unpacked_hidden --prep $O/prep_hidden --gpu $gpu > $O/$tag/test_hidden.log 2>&1
$E/bin/python $H/eval_pilot1.py $O/$tag/pilot1 --ckpt $ck --repo $repo --broad $broad --gpu $gpu > $O/$tag/pilot1.log 2>&1
touch $O/$tag/EVAL_DONE
