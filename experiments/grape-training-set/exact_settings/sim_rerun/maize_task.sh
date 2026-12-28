#!/usr/bin/env bash
# maize_task.sh SRC OUT MODE FAMILY  : prep + n2m + CPU decode
set -euo pipefail
E=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/simulated_rhampSeq_results/exact_settings
$E/scripts/prep_one.sh "$1" "$2" "$3" "$4" && $E/scripts/maize_decode_one.sh "$2" && echo "ok $2" || echo "FAIL $2"
