#!/usr/bin/env python
"""Time and peak GPU memory of the whole-chromosome decode (this branch's infer_real_founder_pairs, timings=) on a
prepared grape decode folder (grape_decode.py's input: windowed.npy, map.tsv) with the grape hand-off settings,
optionally also the full pair lattice (--lattice-too) and a check that both give identical calls.

  wo_timing.py --ckpt CKPT --dir RUN [--repeat 2] [--lattice-too] [--out timing.json]
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

NEW = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(NEW / "src"), str(NEW)]
import torch  # noqa: E402
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, INFERENCE_PRESETS, infer_real_founder_pairs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--lattice-too", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = GRITSCRFDiploidIndel.load_from_checkpoint(a.ckpt, map_location=dev, strict=False).eval().to(dev)
    K = int(model.num_parents)
    d = Path(a.dir)
    data = np.load(d / "windowed.npy")
    m = pd.read_csv(d / "map.tsv", sep="\t")
    n_real = np.load(d / "window_founders.npy").shape[1]
    if n_real < K:
        n = n_real; shp = data.shape[:2] + (K - n,)
        tern, lab, dist, cnt = data[..., :n], data[..., n:n + 2], data[..., n + 2:2 * n + 2], data[..., 2 * n + 2:]
        lab = np.where(lab >= n, K, lab).astype(data.dtype)
        data = np.concatenate([tern, np.zeros(shp, data.dtype), lab, dist, np.full(shp, -1, data.dtype), cnt,
                               np.zeros(shp, data.dtype)], axis=2)
    cid = {c: i for i, c in enumerate(dict.fromkeys(m.contig))}
    row_bin = (m.bin.to_numpy(np.int64) * 256 + (m.contig.map(cid).to_numpy(np.int64) << 40)).reshape(data.shape[:2])
    pr = dict(INFERENCE_PRESETS["placedfix_hetdel_hs_peel"]); pr.pop("peel")
    kw = dict(device=dev, batch_size=a.batch, route=True, row_bin=row_bin, knockout="homoroute",
              own=(m.use.to_numpy() == 1).reshape(data.shape[:2]), **pr)
    res = dict(dir=str(d), rows=int(data.shape[0] * data.shape[1]), windows=int(data.shape[0]), K=K,
               device=torch.cuda.get_device_name() if dev == "cuda" else "cpu")
    out = {}
    for name, hd in [("factor", None)] + ([("lattice", "lattice")] if a.lattice_too else []):
        runs = []
        for _ in range(a.repeat):
            tm = {}
            if dev == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                lo, hi = infer_real_founder_pairs(model, data, K, hap_decode=hd, timings=tm, **kw)
            if dev == "cuda":
                torch.cuda.synchronize()
            runs.append(dict(total_s=round(time.time() - t0, 2), **{k: round(v, 3) for k, v in tm.items()},
                             peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == "cuda" else None))
        out[name] = (lo, hi)
        res[name] = runs
    if a.lattice_too:
        own = kw["own"]
        res["factor_vs_lattice_rows_differing"] = int(((out["factor"][0] != out["lattice"][0]) |
                                                      (out["factor"][1] != out["lattice"][1]))[own].sum())
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
