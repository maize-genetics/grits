#!/bin/bash
# runcfg.sh NAME WORKERS THREADS
export LD_LIBRARY_PATH=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/lib; P=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape-wt/experiments/grape-training-set
$P $W/run_batch.py --specs $1.specs.tsv --params $1.params.json --out runs_$1 --workers $2 --threads $3 > runs_$1.log 2>&1
$P $W/matrix_stats.py runs_$1/*/map --reads --tsv $1.stats.tsv > /dev/null 2>&1
