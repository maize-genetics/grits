"""(A) checkpoint for grape stage 2 (maize make_ckpt_A.py, 3-state emission only): a stage-1 checkpoint with the CRF
scalars reset to their initial values (stay_bonus 0, het_w 1, aff_w 1, c_offset log 2, log_xo_scale 0, dos_w 0,
ood_w 0, aff_ood_s 1) and tern_loglik from a lik_table_grape.py JSON (or kept with --keep-emission).

  make_ckpt_A_grape.py STAGE1_CKPT TABLE_JSON OUT [--keep-emission]
"""
import json, math, sys
import torch
src, table, dst = sys.argv[1:4]
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["state_dict"]
if "--keep-emission" not in sys.argv[4:]:
    sd["tern_loglik"] = torch.tensor(json.load(open(table))["tern_loglik"], dtype=torch.float32)
for k, v in (("stay_bonus", 0.0), ("het_w", 1.0), ("aff_w", 1.0), ("c_scale", 1.0), ("c_offset", math.log(2.0)),
             ("log_xo_scale", 0.0), ("dos_w", 0.0), ("ood_w", 0.0), ("aff_ood_s", 1.0)):
    if k in sd:
        sd[k] = torch.tensor(v)
ck["optimizer_states"] = []; ck["lr_schedulers"] = []
torch.save(ck, dst)
print("wrote", dst, {k: [round(x, 3) for x in sd[k].flatten().tolist()] for k in ("tern_loglik", "aff_w", "log_xo_scale", "dos_w", "ood_w")})
