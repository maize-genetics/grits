"""Grape pilot: make a 61-founder, amplicon-density refmap matrix readable by the 25-founder maize checkpoint.

  grape_prepare.py IN_DIR OUT_DIR [--keep 25] [--min-rows 64]

Two adaptations, both experimental:
 1. Founders: keep the reference (if it is a column) plus the best-supported others (most rows with a MATCH),
    25 in total, chosen per sample. Calls can only ever name a kept founder.
 2. Rows: the model reads 512-row windows and most grape chromosomes have fewer than 512 rows here. A chromosome
    with n < 512 rows becomes one window, its rows followed by their mirror image (reversed, then forward again...)
    up to 512, so the founder path is continuous at each joint. A chromosome with n >= 512 rows becomes overlapping
    512-row windows that end exactly at its last row. Calls are kept only for original rows (map.tsv).
Writes OUT_DIR/raw.npy, raw.npy.bins.tsv, raw.npy.gametes.tsv, map.tsv, founders.tsv.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--keep", type=int, default=25); ap.add_argument("--min-rows", type=int, default=64)
ap.add_argument("--select", default="global", choices=["global", "chrom"], help="choose the kept founders once per sample, or separately for each chromosome")
ap.add_argument("--only", default=None, help="comma-separated founder names: use exactly these (the decode pads up to the model size)")
ap.add_argument("--ref", default="PN40024-T2T"); ap.add_argument("--window", type=int, default=512)
a = ap.parse_args()
inp, out, W = Path(a.inp), Path(a.out), a.window
out.mkdir(parents=True, exist_ok=True)
arr = np.load(inp / "reads.npy")
g = pd.read_csv(inp / "reads.npy.gametes.tsv", sep="\t").sort_values("gameteIndex")
names = g["sampleName"].tolist(); K = len(names)
assert arr.shape[1] == 3 * K + 2, (arr.shape, K)
bins = pd.read_csv(inp / "reads.npy.bins.tsv", sep="\t")
tern = arr[:, K:2 * K]
def choose(rows):
    if a.only:
        return [names.index(x) for x in a.only.split(",")]
    sup = (tern[rows] == 1).sum(0)
    order = [i for i in np.argsort(-sup, kind="stable")]
    k = [names.index(a.ref)] if a.ref in names else []
    k += [i for i in order if i not in k][: a.keep - len(k)]
    return k[:1] + sorted(k[1:], key=lambda i: names[i]) if a.ref in names else sorted(k, key=lambda i: names[i])
def colsel(k):
    return np.concatenate([np.array(k), K + np.array(k), 2 * K + np.array(k), [3 * K, 3 * K + 1]])
support = (tern == 1).sum(0)
keep = choose(np.arange(len(tern)))
pd.DataFrame({"founder": names, "match_rows": support, "kept_global": [i in keep for i in range(K)]}) \
    .sort_values("match_rows", ascending=False).to_csv(out / "founders.tsv", sep="\t", index=False)
lost_n, parts, keeps = 0, [], []
src, contigs, binv, use, skipped = [], [], [], [], []
for contig, idx in bins.groupby("contig", sort=False).indices.items():
    idx = np.sort(idx); n = len(idx)
    if n < a.min_rows:
        skipped.append((contig, n)); continue
    kc = keep if a.select == "global" else choose(idx)
    lost_n += int(((tern[idx] == 1).any(1) & ~(tern[idx][:, kc] == 1).any(1)).sum())
    if n < W:
        cyc = np.concatenate([np.arange(n), np.arange(n - 1, -1, -1)])
        sel = np.resize(cyc, W)
        wins = [(sel, np.arange(W) < n)]
    else:
        starts = list(range(0, n - W + 1, W))
        if starts[-1] != n - W: starts.append(n - W)
        wins, done = [], 0
        for j, s in enumerate(starts):
            sel = np.arange(s, s + W)
            nxt = starts[j + 1] if j + 1 < len(starts) else n
            hi = n if j + 1 == len(starts) else (s + W + nxt) // 2      # split each overlap at its middle
            wins.append((sel, (sel >= done) & (sel < hi))); done = hi
    for j, (sel, u) in enumerate(wins):
        src.append(idx[sel]); use.append(u); parts.append(arr[idx[sel]][:, colsel(kc)]); keeps.append(kc); contigs += [f"{contig}#{j}"] * W; binv.append(bins["bin"].to_numpy()[idx[sel]])
src, use, binv = np.concatenate(src), np.concatenate(use), np.concatenate(binv)
np.save(out / "raw.npy", np.concatenate(parts))
np.save(out / "window_founders.npy", np.array(keeps))
lost = lost_n / max(1, int(use.sum()))
pd.DataFrame({"row": np.arange(len(src)), "contig": contigs, "bin": binv}).to_csv(out / "raw.npy.bins.tsv", sep="\t", index=False)
pd.DataFrame({"gameteIndex": range(len(keep)), "sampleName": [names[i] if (a.select == "global" or a.only) else f"slot{j}" for j, i in enumerate(keep)]}).to_csv(out / "raw.npy.gametes.tsv", sep="\t", index=False)
pd.DataFrame({"row": np.arange(len(src)), "src_row": src, "contig": [c.split("#")[0] for c in contigs], "bin": binv, "use": use.astype(int)}) \
    .to_csv(out / "map.tsv", sep="\t", index=False)
assert sorted(src[use]) == sorted(np.concatenate([np.sort(i) for c, i in bins.groupby("contig", sort=False).indices.items() if len(i) >= a.min_rows]))
pd.Series(names).to_csv(out / "all_founders.txt", index=False, header=False)
print(f"{inp.name} [{a.select}]: {arr.shape[0]} rows, {K} founders -> kept {len(keep)}; rows whose only matches were dropped founders: {100*lost:.2f}%; "
      f"windows {len(src)//W}; skipped contigs {skipped}")
