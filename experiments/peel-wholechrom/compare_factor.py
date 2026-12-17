"""Full pair lattice vs factorised decode on the same inputs (run_verify.sh output):
  compare_factor.py VERIFY_DIR
Per input x arm: byte-identical calls.tsv or not, rows differing, and (WGS) score differences; timing side by side.
Writes VERIFY_DIR/equivalence.tsv and VERIFY_DIR/speed.tsv."""
import filecmp, sys
from pathlib import Path
import numpy as np, pandas as pd

V = Path(sys.argv[1])
rows = []
A, B = V / "amp_full", V / "amp_factor"
for f in sorted(A.glob("*/**/calls.tsv")):
    rel = f.relative_to(A); g = B / rel
    if not g.exists():
        continue
    arm, tag = rel.parts[0], "/".join(rel.parts[1:-1])
    same = filecmp.cmp(f, g, shallow=False)
    x, y = pd.read_csv(f, sep="\t"), pd.read_csv(g, sep="\t")
    d = int(((x.parent1 != y.parent1) | (x.parent2 != y.parent2)).sum())
    rows.append(dict(item=tag, kind="amplicon" if not tag.startswith("F05") else "wgs_real", arm=arm,
                     byte_identical=same, rows=len(x), rows_differing=d))
for f in sorted((V / "wgs_full").glob("*/*.calls.npz")):
    arm, s = f.parent.name, f.name.split(".")[0]
    g = V / "wgs_factor" / arm / f.name
    if not g.exists():
        continue
    x, y = np.load(f), np.load(g)
    u = x["use"]
    d = int(((x["lo"] != y["lo"]) | (x["hi"] != y["hi"]))[u].sum())
    rows.append(dict(item=f"wgs_sim/{s}", kind="wgs_sim", arm=arm, byte_identical=d == 0, rows=int(u.sum()),
                     rows_differing=d))
E = pd.DataFrame(rows)
sc = []
for arm in ("win", "winpeel", "wc", "wcpeel"):
    p, q = V / "wgs_full" / arm / "scores.tsv", V / "wgs_factor" / arm / "scores.tsv"
    if p.exists() and q.exists():
        x, y = pd.read_csv(p, sep="\t").set_index("sample"), pd.read_csv(q, sep="\t").set_index("sample")
        for col in ("hap_acc", "hap_tie", "sw_called"):
            sc.append(dict(arm=arm, measure=col, max_abs_diff=float((x[col] - y.loc[x.index, col]).abs().max())))
E.to_csv(V / "equivalence.tsv", sep="\t", index=False)
print(E.groupby(["kind", "arm"]).agg(n=("item", "size"), identical=("byte_identical", "sum"),
                                     rows=("rows", "sum"), rows_differing=("rows_differing", "sum")).to_string())
if sc:
    print(pd.DataFrame(sc).to_string(index=False))
# speed
sp = []
for mode in ("full", "factor"):
    t = V / f"amp_{mode}" / "timing.tsv"
    if t.exists():
        x = pd.read_csv(t, sep="\t"); x["mode"] = mode; sp.append(x[["tag", "arm", "mode", "seconds", "peak_alloc_MB", "windows"]])
    for arm in ("win", "winpeel", "wc", "wcpeel"):
        p = V / f"wgs_{mode}" / arm / "scores.tsv"
        if p.exists():
            x = pd.read_csv(p, sep="\t")
            sp.append(pd.DataFrame(dict(tag="wgs_sim/" + x["sample"], arm=arm, mode=mode,
                                        seconds=x.seconds, peak_alloc_MB=x.peak_alloc_MB, windows=x.windows,
                                        depth=x.depth)))
S = pd.concat(sp)
S.to_csv(V / "speed.tsv", sep="\t", index=False)
W = S.pivot_table(index=["tag", "arm"], columns="mode", values=["seconds", "peak_alloc_MB"])
print(W.round(1).to_string())
