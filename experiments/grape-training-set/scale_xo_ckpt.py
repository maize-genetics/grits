"""Decode-time crossover multiplier: copy a stage-2 checkpoint with its window crossover scale multiplied by M
(log_xo_scale += log M); nothing else changes.
  scale_xo_ckpt.py IN_CKPT OUT_CKPT M"""
import math, sys
import torch
src, dst, m = sys.argv[1], sys.argv[2], float(sys.argv[3])
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["state_dict"]
old = float(sd["log_xo_scale"])
sd["log_xo_scale"] = torch.tensor(old + math.log(m), dtype=sd["log_xo_scale"].dtype)
torch.save(ck, dst)
print(f"{src} -> {dst}: xo_scale {math.exp(old):.4f} -> {math.exp(float(sd['log_xo_scale'])):.4f}")
