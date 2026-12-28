"""Turn a K=25 GRITSCRFDiploidIndel checkpoint into a warm-start checkpoint for a K-founder model.

  k61_warmstart.py IN.ckpt OUT.ckpt --k 61

Only the pair-table buffers depend on K (pi, pj, pair_table, nsw_pair, homo_mask, newf1, newf2); they are
dropped so the new model keeps its own (rebuilt for K), and hyper_parameters.num_parents is set to K. Every
learned weight (encoder, heads, CRF scalars) is copied unchanged. Then builds the K model, loads the result
with strict=False and checks that the only missing keys are those buffers.
"""
import argparse, sys
import torch

KDEP = ("pi", "pj", "pair_table", "nsw_pair", "homo_mask", "newf1", "newf2")

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--k", type=int, default=61)
a = ap.parse_args()
ck = torch.load(a.inp, map_location="cpu", weights_only=False)
sd = {k: v for k, v in ck["state_dict"].items() if k not in KDEP}
hp = dict(ck["hyper_parameters"]); hp["num_parents"] = a.k
torch.save({"state_dict": sd, "hyper_parameters": hp, "source": a.inp,
            "pytorch-lightning_version": ck.get("pytorch-lightning_version", "2.0.0")}, a.out)
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel
m = GRITSCRFDiploidIndel(**hp)
missing, unexpected = m.load_state_dict(sd, strict=False)
assert set(missing) == set(KDEP) and not unexpected, (missing, unexpected)
print(f"wrote {a.out}: {len(sd)} tensors, {sum(v.numel() for v in sd.values()):,} values; K={a.k} P={m.P}; "
      f"missing only the K buffers: OK")
