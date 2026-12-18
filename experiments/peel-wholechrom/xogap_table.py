"""Table for the xo_gap check: whole chromosome (no peel, factorised) without vs with xo_gap=77563, simulated WGS test
individuals (runs/v2wgs/wgs_xogap/part*/{wc,wcgap}/scores.tsv), means by depth bin x panel; only individuals scored
in both arms. Writes runs/v2wgs/wgs_xogap/table.tsv and prints it."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
O = Path(sys.argv[1])
x = pd.concat([pd.read_csv(f, sep="\t", keep_default_na=False) for f in glob.glob(str(O / "part*/*/scores.tsv"))])
both = set(x[x.arm == "wc"]["sample"]) & set(x[x.arm == "wcgap"]["sample"])
x = x[x["sample"].isin(both)].copy()
x["bin"] = pd.cut(x.depth, [0, 0.3, 1.0, 10], labels=["0.1-0.3x", "0.3-1x", "1-4x"])
x["panel"] = np.where(x.diverged.astype(str) != "", "diverged", "in-panel")
rows = []
for key, g in list(x.groupby(["bin", "panel"], observed=True)) + [(("all", "all"), x)]:
    r = dict(depth=key[0], panel=key[1], n=g["sample"].nunique())
    for a in ("wc", "wcgap"):
        h = g[g.arm == a]
        r.update({f"name_{a}": 100 * h.hap_acc.mean(), f"ident_{a}": 100 * h.hap_tie.mean(),
                  f"changes_{a}": h.sw_called.mean(), f"sec_{a}": h.seconds.mean()})
    r["changes_true"] = g[g.arm == "wc"].sw_true.mean()
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(O / "table.tsv", sep="\t", index=False, float_format="%.3f")
pd.set_option("display.width", 250)
print(t.round(2).to_string(index=False))
