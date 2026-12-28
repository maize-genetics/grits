G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape
DM=$G/decode_modes
REPO=/local/workdir/zrm22/HackathonJun2026/grits_workdir/peel-wc-wt
H=$REPO/experiments/peel-wholechrom
PY=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python
export LD_LIBRARY_PATH=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/lib
export PYTHONDONTWRITEBYTECODE=1
declare -A CKPT=([v2wgs]=$G/models/checkpoints/grape-v2wgs-stage2/last.ckpt [v1]=$G/models/checkpoints/grape-v1-stage2/last.ckpt)
