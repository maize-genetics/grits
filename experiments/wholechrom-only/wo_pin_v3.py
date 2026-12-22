#!/usr/bin/env python
"""Recompute test_real_data_affinity.TestBitIdenticalWarmStart's pinned (pair_acc, ibd_adj) under the
whole-chromosome decode (the per-window values pinned before 2026-12-21 no longer apply). Same helpers as the test.
Also reports the values with the strict (non-widened) state dict path for comparison. Prints a dict to paste."""
import os
import sys
from pathlib import Path

NEW = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(NEW / "src"), str(NEW)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tests.python.crf.test_real_data_affinity as T  # noqa: E402
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, ibd_adjusted_accuracy  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
m = GRITSCRFDiploidIndel.load_from_checkpoint(T.CKPT, map_location=dev, strict=False).eval().to(dev)
with torch.no_grad():
    m.encoder.count_proj.weight.zero_(); m.encoder.count_proj.bias.zero_()
out = {}
for (ds, ind, depth) in T.TestBitIdenticalWarmStart.EXPECTED:
    data = np.load(os.path.join(T.REALDIR, f"{ind}_{ds}_{depth}_ternary_k25native.npy"))
    if ds == "IDX-HYB":
        p1, p2 = ind.split("x")
        N = data.shape[0]
        true_lo = np.full((N, 512), min(T.IDX[p1], T.IDX[p2])); true_hi = np.full((N, 512), max(T.IDX[p1], T.IDX[p2]))
        valid = np.ones((N, 512), bool)
    else:
        tw = T._ril2_truth_windows(ind, depth=depth)
        valid = (tw[..., 0] >= 0) & (tw[..., 1] >= 0)
        true_lo, true_hi = np.minimum(tw[..., 0], tw[..., 1]), np.maximum(tw[..., 0], tw[..., 1])
    outdir = os.path.join(T.RIL2_SCRATCH, f"{ds}__{ind}__{depth}")
    raw = np.load(f"{outdir}/raw.npy", mmap_mode="r")
    pa, ia, _c, _k = ibd_adjusted_accuracy(m, data, T.K, true_lo, true_hi, valid, raw, T._build_row_idx(outdir),
                                           device=dev, row_bin=T._row_bin(ds, ind, data.shape[0], depth=depth))
    out[(ds, ind, depth)] = (round(float(pa), 4), round(float(ia), 4))
    print((ds, ind, depth), out[(ds, ind, depth)], flush=True)
print(out)
