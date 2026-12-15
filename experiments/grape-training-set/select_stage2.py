"""Stage-2 selection on validation decodes (val_select.sh): among candidates within --margin points of the best
per-haplotype identical-sequence (tie-aware) accuracy, the one whose called/true crossover ratio is closest to 1.
  select_stage2.py EVAL_ROOT SUBDIR TAG [TAG ...]       SUBDIR = val_inpanel | val_hidden"""
import sys
from pathlib import Path
import pandas as pd
root, sub, tags = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
margin = 0.3
rows = []
for t in tags:
    s = pd.read_csv(root / t / sub / "scores.tsv", sep="\t")
    rows.append(dict(model=t, n=len(s), tie_acc=s.hap_ibd.mean(), hap_acc=s.hap_acc.mean(), sw_called=s.sw_called.mean(),
                     sw_true=s.sw_true.mean(), xo_ratio=s.sw_called.mean() / s.sw_true.mean()))
d = pd.DataFrame(rows)
best = d.tie_acc.max()
d["within_margin"] = d.tie_acc >= best - margin
pick = d[d.within_margin].assign(dev=lambda x: (x.xo_ratio - 1).abs()).sort_values("dev").iloc[0].model
d["selected"] = d.model == pick
print(d.round(3).to_string(index=False))
