#!/usr/bin/env python
"""88-founder panel table: SNP+RC (full AnchorWave genotypes, restrict_score.py label aw88) of OLD = stored A1base
(per-window factorised decode + peel, restricted-decode run of 2026-12-01) vs WCP / WCN (this branch), same rows and
oracle route; founder-pair changes per haplotype from the BEDs; factorised-vs-lattice identity (WCPL rows).
Writes results/wholechrom_only/k88_rows.tsv, k88_class.tsv."""
import filecmp
import json
from pathlib import Path

import pandas as pd

W = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir")
NEWS = W / "scratch/wholechrom_only/k88"
OLDS = W / "scratch/restrict88"
R = W / "results/wholechrom_only"


def changes(bed_dir):
    n = 0
    for f in sorted(Path(bed_dir).glob("*.bed")):
        d = pd.read_csv(f, sep="\t")
        if len(d) < 2:
            continue
        a = [frozenset((x, y)) for x, y in zip(d.parent1, d.parent2)]
        n += sum(p != q for p, q in zip(a, a[1:]))
    return n


rows = []
for dep in ("0.1", "1.0"):
    for arm, root, tag in (("OLD", OLDS, f"A1base_{dep}"), ("WCP", NEWS, f"WCP_{dep}"), ("WCN", NEWS, f"WCN_{dep}")):
        for f in sorted((root / "score" / "aw88" / tag).glob("*.json")):
            j = json.loads(f.read_text())
            key = j["row_key"]
            dd = root / "dec" / tag / key
            m = json.loads((dd / "meta.json").read_text())
            sec = m.get("seconds", m.get("multi_seconds"))
            rows.append(dict(depth=dep, arm=arm, key=key, cls=key.split("__")[1], snprc=100 * j["snprc_error_rate"],
                             allsites=100 * j["error_rate"], called=j.get("called_frac"),
                             pair_changes=changes(dd / "bed"), seconds=sec, gpu_peak_gb=m.get("gpu_peak_gb")))
t = pd.DataFrame(rows)
R.mkdir(parents=True, exist_ok=True)
t.to_csv(R / "k88_rows.tsv", sep="\t", index=False, float_format="%.5g")
# same rows in every arm only
keys = t.groupby(["depth", "key"]).arm.nunique()
both = set(k for k, n in keys.items() if n == t.arm.nunique())
tt = t[[(d, k) in both for d, k in zip(t.depth, t.key)]]
c = tt.groupby(["depth", "cls", "arm"]).agg(n=("key", "size"), snprc=("snprc", "mean"), allsites=("allsites", "mean"),
                                         called=("called", "mean"), pair_changes=("pair_changes", "mean"),
                                         seconds_median=("seconds", "median"))
c = c.reset_index()
c.to_csv(R / "k88_class.tsv", sep="\t", index=False, float_format="%.4g")
print(c.to_string(index=False))
lat = []
for d in sorted((NEWS / "dec" / "WCPL_0.1").glob("*")):
    a, b = d / "bed", NEWS / "dec" / "WCP_0.1" / d.name / "bed"
    if a.is_dir() and b.is_dir():
        fa = sorted(x.name for x in a.iterdir())
        lat.append((d.name, fa == sorted(x.name for x in b.iterdir()) and
                    all(filecmp.cmp(a / n, b / n, shallow=False) for n in fa)))
print("K=88 factorised vs lattice BED identical:", lat)
(R / "k88_factor_vs_lattice.tsv").write_text("row\tbed_identical\n" + "".join(f"{k}\t{v}\n" for k, v in lat))
