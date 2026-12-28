#!/usr/bin/env bash
# Every tests/python/crf file separately (timeout ${TO:-1200} s each, CPU only); one summary line per file.
#   run_tests_perfile.sh REPO OUT
set -uo pipefail
. "$(dirname "$0")/env.sh"
R=$1; O=$2; : > "$O"
for f in $(ls $R/tests/python/crf/test_*.py); do
  s=$(date +%s)
  r=$(cd $R && CUDA_VISIBLE_DEVICES= PYTHONPATH=$R/src:$R OMP_NUM_THREADS=2 \
      timeout ${TO:-1200} taskset -c ${CORES:-16-19} $PY -m pytest -q -p no:cacheprovider $f 2>&1 | tail -1)
  echo "$(basename $f)	$r	$(( $(date +%s)-s ))s" >> "$O"
done
echo ALLDONE >> "$O"
