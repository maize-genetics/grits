#!/bin/bash
# Decode-only over-switching diagnostics (GPU 1): diag_decode.sh TAG CKPT [KNOCKOUTS] [PRESET]  (PRESET: INFERENCE_PRESETS key, default placedfix_hetdel_hs_peel)
#   KNOCKOUTS: extra infer_real_founder_pairs knockouts via GRAPE_EXTRA_KNOCKOUT (e.g. xoconst, xofix=0.5, ood0, gatemean, headstats)
#   writes model_eval/TAG/val_inpanel (60 simulated validation individuals, all 61 offered) and
#   model_eval/TAG/pilot1/real/parents4/<lib> for the 20 DISCOVERY plants only (inputs from pilot1_batch2), then DIAG_DONE
set -uo pipefail
tag=$1 ck=$2; export GRAPE_EXTRA_KNOCKOUT=${3:-} GRAPE_PRESET=${4:-}
H=$(cd "$(dirname "$0")" && pwd)
E=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default; export LD_LIBRARY_PATH=$E/lib
G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape; O=$G/model_eval; B2=$G/pilot1_batch2
$H/gpu1_free.sh || { echo "STOP: GPU 1 in use by another user before $tag"; exit 3; }
$H/val_select.sh $tag $ck 1 || echo "val_select failed $tag"
dirs=()
for lib in $(awk -F'\t' '$5=="discovery"{print $2}' $B2/phase_split.tsv); do
  d=$O/$tag/pilot1/real/parents4/$lib; mkdir -p $d
  for f in windowed.npy map.tsv all_founders.txt window_founders.npy; do [ -e $d/$f ] || ln -s $B2/real/parents4/$lib/$f $d/$f; done
  [ -e $d/calls.tsv ] || dirs+=($d)
done
$H/gpu1_free.sh || { echo "STOP: GPU 1 in use by another user before $tag pilot1"; exit 3; }
[ ${#dirs[@]} -gt 0 ] && CUDA_VISIBLE_DEVICES=1 $E/bin/python $G/pilot1_decode/scripts/grape_decode.py $(cd $H/../.. && pwd) $ck "${dirs[@]}" > $O/$tag/discovery_decode.log 2>&1
touch $O/$tag/DIAG_DONE
