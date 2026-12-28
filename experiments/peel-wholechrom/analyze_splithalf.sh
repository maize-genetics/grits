#!/usr/bin/env bash
# Score the F05 split-half decodes of run_splithalf.sh with analyze_splithalf.py (copied unchanged from
# grape-wgs-sim/decode/depth_splithalf, branch local/grape-wgs-sim): symlink layout runs/<half>_<depth>/<arm>.
#   analyze_splithalf.sh MODEL
set -uo pipefail
. "$(dirname "$0")/env.sh"
M=$1; O=$DM/runs/$M/splithalf; S=$O/layout/F05
for d in $O/*/[AB]_d*; do [ -d "$d" ] || continue; arm=$(basename $(dirname $d)); t=$(basename $d)
  mkdir -p $S/runs/$t; ln -sfn $d $S/runs/$t/$arm; done
$PY $H/analyze_splithalf.py $S $G/pilot2_results/depth_splithalf/inputs/F05 $G/model_eval/wgs_splithalf/founders_all61.tsv \
  $O/results.tsv --arms win,winpeel,wc,wcpeel --no-evidence > $O/analyze.log 2>&1
