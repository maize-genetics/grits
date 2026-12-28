# env.sh: paths for the whole-chromosome-only validation (source it)
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir
NEW=$W/wholechrom-only-wt                      # this branch (local/wholechrom-only)
OLD=$W/peel-wc-wt                              # parent branch local/peel-wholechrom f0662cb (per-window default), read-only
S=$W/scratch/wholechrom_only
H=$NEW/experiments/wholechrom-only
E=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default
PY=$E/bin/python
CK=/workdir/shared_files/grits_model/v6cfullfe-stage2B/last.ckpt
export LD_LIBRARY_PATH=$E/lib PYTHONDONTWRITEBYTECODE=1 GRITS_WORKDIR=$W PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GRITS_REFMAP_ROOT=/workdir/zrm22/HackathonJun2026/ropebwt_refMap PATH=/programs/samtools-1.20/bin:$E/bin:$PATH
