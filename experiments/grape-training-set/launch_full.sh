#!/usr/bin/env bash
# Full grape training-set generation (stage C): nohup, resumable, 16 workers x 2 refmap threads (32 cores).
set -u
OUT=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_full
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape-wt/experiments/grape-training-set
export LD_LIBRARY_PATH=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/lib
P=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python
cd $OUT
mkdir -p $OUT/tmp
rm -f $OUT/tmp/STOP_WATCHDOG
nohup $W/load_watchdog.sh $OUT/tmp/PAUSE $OUT/tmp/STOP_WATCHDOG > $OUT/tmp/watchdog.log 2>&1 &
echo $! > $OUT/tmp/watchdog.pid
$P $W/run_batch.py --specs $OUT/specs.tsv --params $OUT/params.json --out $OUT/individuals --workers 16 --threads 2 \
   --post package --pause-file $OUT/tmp/PAUSE
touch $OUT/tmp/STOP_WATCHDOG
