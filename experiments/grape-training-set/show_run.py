"""Print a run's last validation metrics (TensorBoard) and the fitted CRF scalars of a checkpoint.
  show_run.py LOGDIR CKPT"""
import sys, glob
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ev = EventAccumulator(sorted(glob.glob(sys.argv[1] + "/version_*"))[-1]); ev.Reload()
print({t: round(ev.Scalars(t)[-1].value, 4) for t in ev.Tags()["scalars"] if t.startswith("val")})
sd = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["state_dict"]
print({k: [round(v, 3) for v in sd[k].float().flatten().tolist()] for k in ("tern_loglik", "log_xo_scale", "aff_w", "dos_w", "ood_w", "aff_ood_s", "het_w") if k in sd})
