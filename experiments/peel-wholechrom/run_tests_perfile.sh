#!/usr/bin/env bash
# Run every tests/python/crf file separately (timeout 1200 s each, CPU only, cores 9-11) for REPO; one line per file.
#   run_tests_perfile.sh REPO OUT
set -uo pipefail
. "$(dirname "$0")/env.sh"
R=$1; O=$2; : > "$O"
for f in $(ls $R/tests/python/crf/test_*.py); do
  r=$(cd $R && CUDA_VISIBLE_DEVICES= GRITS_WORKDIR=/local/workdir/zrm22/HackathonJun2026/grits_workdir PYTHONPATH=$R/src:$R OMP_NUM_THREADS=3 \
      timeout 1200 taskset -c 9-11 $PY -m pytest -q -p no:cacheprovider $f 2>&1 | tail -1)
  echo "$(basename $f)	$r" >> "$O"
done
echo ALLDONE >> "$O"
