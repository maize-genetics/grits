#!/usr/bin/env bash
# grape_decode_gpu.sh SET_ROOT LOG   decode every <SET_ROOT>/<family>/simNNNNN with grape-v1-stage2 on GPU 0 (grape-wt)
set -euo pipefail
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir
export LD_LIBRARY_PATH=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/lib
dirs=$(ls -d $1/*/sim0*/ | sed 's#/$##')
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} /local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python -I $W/grape/run_guide/grape_decode.py ${REPO:-$W/grape-wt} $W/grape/models/checkpoints/grape-v1-stage2/last.ckpt $dirs > $2 2>&1
touch $2.done
