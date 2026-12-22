#!/usr/bin/env python
"""Maize evaluation-corpus tables for the whole-chromosome-only change (after fast_eval_ckpt + eval_suite runs).

  wo_tables.py            -> results/wholechrom_only/{maize_class.tsv, maize_tables.md, factor_vs_lattice.tsv,
                             maize_timing.tsv}
Models (eval_suite names): wo_perwindow_peel (OLD, parent-branch default re-decoded), wo_wholechrom_peel (WCP),
wo_wholechrom_nopeel (WCN). SNP+RefCall error first (project rule), then gene-window error per event, coverage.
"""
import filecmp
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir")
ES = W / "results/eval_suite"
R = W / "results/wholechrom_only"
MODELS = {"OLD": "wo_perwindow_peel", "WCP": "wo_wholechrom_peel", "WCN": "wo_wholechrom_nopeel"}
CLASSES = ["IDX-INBRED", "IDX-HYB", "IDX-RIL2", "MIX-HYB", "MIX-RIL2", "OUT-INBRED", "OUT-HYB", "OUT-RIL2"]


def load(arm):
    m = MODELS[arm]
    c = pd.read_csv(ES / m / "class_summary.tsv", sep="\t")
    c = c[["depth", "dataset", "snprc_err", "all_err", "genome_covered", "snprc_called_frac"]].copy()
    g = ES / m / "genewindow_v2" / "summary.tsv"
    if g.exists():
        g = pd.read_csv(g, sep="\t")
        g = g[g.level == "class"][["depth", "group", "event_err_pct", "pct_uncalled_bp", "n_hapwin", "scored"]]
        g = g.rename(columns={"group": "dataset"})
        c = c.merge(g, on=["depth", "dataset"], how="left")
    c["arm"] = arm
    n = pd.read_csv(ES / m / "per_sample.tsv", sep="\t").groupby(["depth", "dataset"]).size().rename("n")
    return c.merge(n.reset_index(), on=["depth", "dataset"])


def main():
    R.mkdir(parents=True, exist_ok=True)
    t = pd.concat([load(a) for a in MODELS if (ES / MODELS[a] / "class_summary.tsv").exists()])
    t["snprc_pct"] = 100 * t.snprc_err
    t["all_pct"] = 100 * t.all_err
    t["cov_pct"] = 100 * t.genome_covered
    t.to_csv(R / "maize_class.tsv", sep="\t", index=False, float_format="%.5g")
    md = []
    for dep in sorted(t.depth.unique()):
        md.append(f"\n### {dep}x (5 rows per class; mean over rows)\n")
        md.append("| class | SNP+RC % OLD | WCP | WCN | gene-window per event % OLD | WCP | WCN | coverage % OLD / WCP / WCN "
                  "| all-sites % OLD / WCP / WCN |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for c in CLASSES:
            x = t[(t.depth == dep) & (t.dataset == c)].set_index("arm")
            if x.empty:
                continue
            f = lambda col, a, d=3: (f"{x.loc[a, col]:.{d}f}" if a in x.index and pd.notna(x.loc[a, col]) else "-")
            md.append(f"| {c} | {f('snprc_pct', 'OLD')} | {f('snprc_pct', 'WCP')} | {f('snprc_pct', 'WCN')} | "
                      f"{f('event_err_pct', 'OLD')} | {f('event_err_pct', 'WCP')} | {f('event_err_pct', 'WCN')} | "
                      f"{f('cov_pct', 'OLD', 1)} / {f('cov_pct', 'WCP', 1)} / {f('cov_pct', 'WCN', 1)} | "
                      f"{f('all_pct', 'OLD', 2)} / {f('all_pct', 'WCP', 2)} / {f('all_pct', 'WCN', 2)} |")
    (R / "maize_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    # factorised (WCP) vs full pair lattice (WCPL): BED byte identity per row + timings
    rows, tim = [], []
    for dep, suf in (("0.1", "01"), ("1.0", "1x")):
        for sc in ("idx", "mix", "out"):
            for tag in ("WCP", "WCPL", "WCN", "OLD"):
                for f in sorted((W / "results" / f"wo{tag}_{suf}_{sc}_fast").glob("*.json")):
                    j = json.loads(f.read_text())
                    dt = j.get("decode_timings") or {}
                    tim.append(dict(depth=dep, arm=tag, row=j["row_key"].split("__", 1)[1], wall_s=j["wall_seconds"],
                                    **dt))
            a = W / "scratch" / f"woWCP_{suf}_{sc}_fast"
            b = W / "scratch" / f"woWCPL_{suf}_{sc}_fast"
            if not (a.is_dir() and b.is_dir()):
                continue
            for d in sorted(a.iterdir()):
                key = d.name.split("__", 1)[1]
                e = b / f"woWCPL_{suf}__{key}" / "bed"
                if not e.is_dir():
                    continue
                fa = sorted(p.name for p in (d / "bed").iterdir())
                fb = sorted(p.name for p in e.iterdir())
                same = fa == fb and all(filecmp.cmp(d / "bed" / n, e / n, shallow=False) for n in fa)
                rows.append(dict(depth=dep, row=key, bed_identical=same))
    fl = pd.DataFrame(rows)
    fl.to_csv(R / "factor_vs_lattice.tsv", sep="\t", index=False)
    if len(fl):
        print("\nfactorised vs lattice BED identical:", fl.groupby("depth").bed_identical.agg(["sum", "count"]).to_dict())
    tm = pd.DataFrame(tim)
    tm.to_csv(R / "maize_timing.tsv", sep="\t", index=False, float_format="%.4g")
    if len(tm):
        print(tm.groupby(["depth", "arm"])[[c for c in ("wall_s", "decode_s", "decode_peak_gb", "forward_peak_gb")
                                             if c in tm]].agg(["median", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
