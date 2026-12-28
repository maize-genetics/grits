#!/bin/bash
# Validation decode for stage-2 model selection: val_select.sh TAG CKPT GPU [hidden]
#   in-panel: 60 validation individuals (model_eval/val_inpanel60.txt), all 61 offered
#   hidden:   75 hidden-accession validation individuals scored against the smoothed truth (matrix_heldout_s.npz)
set -euo pipefail
tag=$1 ck=$2 gpu=$3 set=${4:-inpanel}
H=$(cd "$(dirname "$0")" && pwd)
E=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default; export LD_LIBRARY_PATH=$E/lib
O=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/model_eval
mkdir -p $O/$tag
if [ $set = hidden ]; then
  $E/bin/python $H/eval_k61.py $O/$tag/val_hidden $(cat $O/val_hidden75.txt) --ckpt $ck --modes all --matrix matrix_heldout_s.npz \
    --unpacked $O/unpacked_val_hidden_s --prep $O/prep_val_hidden --gpu $gpu > $O/$tag/val_hidden.log 2>&1
else
  $E/bin/python $H/eval_k61.py $O/$tag/val_inpanel $(cat $O/val_inpanel60.txt) --ckpt $ck --modes all \
    --unpacked $O/unpacked_val_inpanel --prep $O/prep_val_inpanel --gpu $gpu > $O/$tag/val_inpanel.log 2>&1
fi
