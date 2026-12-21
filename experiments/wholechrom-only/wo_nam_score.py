#!/usr/bin/env python
"""NAM GBS core set: per lane crossovers / purity / het share (realdata-eval xo_score.sample_stats, read-only) and
L1-L2 concordance per RIL (xo_score.replicate_stats) for every arm under scratch/wholechrom_only/nam/<lane>/<arm>.
Writes results/wholechrom_only/nam_{lane,replicate,family}.tsv and prints the per-family / overall medians.
Router-hybrid lanes are reported separately (excluded from the RIL numbers, as in the NAM full-run report)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir")
sys.path.insert(0, str(W / "realdata-wt/experiments/realdata-eval/common"))
import xo_score as xs  # noqa: E402

S = W / "scratch/wholechrom_only/nam"
R = W / "results/wholechrom_only"
ARMS = ["OLD", "WCP", "WCN"]
rows = pd.read_csv(W / "scratch/realrecal/nam_rows.tsv", sep="\t")
out, reps = [], []
for r in rows.itertuples():
    lane = f"{r.ril}_{r.unit}"
    for arm in ARMS:
        d = S / lane / arm
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        s, _ = xs.sample_stats(xs.load_beds(d / "bed", lane), r.founder)
        s["founder_share"] = s.pop("founder")
        out.append(dict(family=r.family, founder=r.founder, ril=r.ril, unit=r.unit, lane=lane, arm=arm,
                        hybrid=m.get("hybrid_used"), seconds=m.get("seconds"), gpu_peak_gb=m.get("gpu_peak_gb"), **s))
t = pd.DataFrame(out)
R.mkdir(parents=True, exist_ok=True)
t.to_csv(R / "nam_lane.tsv", sep="\t", index=False, float_format="%.5g")
hyb = t[t.arm == "OLD"].set_index("lane").hybrid.to_dict()
for (fam, ril), g in rows.groupby(["family", "ril"]):
    for arm in ARMS:
        dd = [S / f"{ril}_L{k}" / arm for k in (1, 2)]
        if not all((x / "meta.json").exists() for x in dd):
            continue
        d1, d2 = (xs.load_beds(x / "bed", f"{ril}_L{k}") for x, k in zip(dd, (1, 2)))
        rr = dict(family=fam, ril=ril, arm=arm, any_hybrid=bool(hyb.get(f"{ril}_L1") or hyb.get(f"{ril}_L2")),
                  **xs.replicate_stats(d1, d2, min_mb=(0, 1)))
        rr.update(xs.replicate_stats(d1, d2, min_mb=(0, 1), b73_bin=True))
        reps.append(rr)
rp = pd.DataFrame(reps)
rp.to_csv(R / "nam_replicate.tsv", sep="\t", index=False, float_format="%.5g")
t["router_hybrid"] = t.lane.map(hyb)
nh = t[t.router_hybrid == False]  # noqa: E712
fam = nh.groupby(["family", "arm"]).agg(lanes=("lane", "size"), xo_median=("xo", "median"),
                                        xo_min1_median=("xo_min1", "median"), purity_median=("purity", "median"),
                                        het_median=("het", "median")).reset_index()
cf = rp[~rp.any_hybrid].groupby(["family", "arm"]).agg(rils=("ril", "size"), concord_median=("concord", "median"),
                                                     concord_b73_median=("concord_b73", "median")).reset_index()
fam = fam.merge(cf, on=["family", "arm"], how="left")
allr = nh.groupby("arm").agg(lanes=("lane", "size"), xo_median=("xo", "median"), xo_min1_median=("xo_min1", "median"),
                             purity_median=("purity", "median"), het_median=("het", "median")).reset_index()
allr = allr.merge(rp[~rp.any_hybrid].groupby("arm").agg(rils=("ril", "size"), concord_median=("concord", "median"),
                                                       concord_mean=("concord", "mean"),
                                                       concord_b73_median=("concord_b73", "median")).reset_index(),
                  on="arm")
allr.insert(0, "family", "ALL (router non-hybrid)")
hy = t[t.router_hybrid == True].groupby("arm").agg(lanes=("lane", "size"), xo_median=("xo", "median"),  # noqa: E712
                                                   purity_median=("purity", "median"), het_median=("het", "median"))
hy = hy.reset_index(); hy.insert(0, "family", "router-hybrid lanes")
res = pd.concat([fam, allr, hy], ignore_index=True)
res.to_csv(R / "nam_family.tsv", sep="\t", index=False, float_format="%.4g")
print(res.to_string(index=False))
print("\nseconds per lane (median) / peak GPU GB (max):",
      t.groupby("arm").agg(sec=("seconds", "median"), gb=("gpu_peak_gb", "max")).to_dict())
