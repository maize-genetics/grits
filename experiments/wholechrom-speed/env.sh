# env.sh: paths for the whole-chromosome speed work (source it)
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir
REF=$W/wholechrom-only-wt                       # reference: local/wholechrom-only (current whole-chromosome decode)
NEW=$W/wc-speed-wt                              # this branch (local/wholechrom-speed)
S=$W/scratch/wholechrom_speed
H=$NEW/experiments/wholechrom-speed
E=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default
PY=$E/bin/python
export LD_LIBRARY_PATH=$E/lib PYTHONDONTWRITEBYTECODE=1 GRITS_WORKDIR=$W PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GRITS_REFMAP_ROOT=/workdir/zrm22/HackathonJun2026/ropebwt_refMap PATH=/programs/samtools-1.20/bin:$E/bin:$PATH
