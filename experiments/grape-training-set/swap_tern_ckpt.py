"""Copy a checkpoint with its read log-likelihood table (tern_loglik, DEL/DIV/MATCH) taken from another checkpoint.
  swap_tern_ckpt.py IN_CKPT TABLE_SOURCE_CKPT OUT_CKPT"""
import sys
import torch
src, tab, dst = sys.argv[1:4]
ck = torch.load(src, map_location="cpu", weights_only=False)
t = torch.load(tab, map_location="cpu", weights_only=False)["state_dict"]["tern_loglik"]
print(f"tern_loglik {ck['state_dict']['tern_loglik'].tolist()} -> {t.tolist()}")
ck["state_dict"]["tern_loglik"] = t.clone().to(ck["state_dict"]["tern_loglik"].dtype)
torch.save(ck, dst)
