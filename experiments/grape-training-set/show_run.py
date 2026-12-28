"""Fitted CRF scalars of stage-2 checkpoints side by side (read from the checkpoints, no TensorBoard).
  show_run.py NAME=CKPT [NAME=CKPT ...]"""
import math, sys
import pandas as pd, torch
rows = []
for a in sys.argv[1:]:
    n, p = a.split("=", 1)
    sd = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
    g = lambda k: float(sd[k]) if k in sd else float("nan")
    rows.append(dict(fit=n, xo_scale=math.exp(g("log_xo_scale")), aff_w=g("aff_w"), aff_ood_s=g("aff_ood_s"),
                     dos_w=g("dos_w"), ood_w=g("ood_w"), tern_loglik=" ".join(f"{v:.2f}" for v in sd["tern_loglik"].tolist())))
print(pd.DataFrame(rows).round(3).to_string(index=False))
