#!/usr/bin/env bash
# run_suite.sh ARM MODEL "NOTE": wait for both depths of the arm, then eval_suite core + gene-window (v2) for it
. "$(dirname "$0")/env.sh"; set -uo pipefail
A=$1; M=$2
until [ -e $S/logs/wo${A}_01.done ] && [ -e $S/logs/wo${A}_1x.done ]; do sleep 60; done
echo "$(date +%m-%d_%H:%M:%S) start suite $M" >> $S/status.txt
cd $NEW/experiments/simval-corpus/scripts
PYTHONPATH=$NEW/src OMP_NUM_THREADS=1 taskset -c ${CORES:-0-23} $PY -W ignore eval_suite.py run --model $M \
  --tags 0.1=wo${A}_01 1.0=wo${A}_1x --note "$3" --sections ${SECTIONS:-core genewindow} --workers ${WK:-4} --gw-threads ${GWT:-6} \
  --gw-jobs 1 > $S/logs/suite_$M.log 2>&1
echo "$(date +%m-%d_%H:%M:%S) end suite $M rc=$?" >> $S/status.txt
touch $S/logs/suite_$M.done
