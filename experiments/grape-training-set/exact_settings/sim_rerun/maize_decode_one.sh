#!/usr/bin/env bash
# maize_decode_one.sh OUT_DIR   (CPU, 2 threads, as run_maize.sh)
set -euo pipefail
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir
export LD_LIBRARY_PATH=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/lib
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 /local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python -I $W/grape/run_guide/grape_decode.py ${REPO:-$W/realdata-wt} /workdir/shared_files/grits_model/v6cfullfe-stage2B/last.ckpt $1 > $1/decode.stdout 2>&1
