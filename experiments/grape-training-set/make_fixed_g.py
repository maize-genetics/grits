"""Copy a split to a constant number of windows per individual, for train_diploid_indel.py's individual-aligned
splits (--founder-affinity / --adaptive-homo need N = individuals x --windows-per-individual).

  make_fixed_g.py --dir OUT_DIR --split train --g 24

Each individual's windows are taken in order and, if it has fewer than G, cycled from its first window again
(repeats are flagged in <split>_G<g>.repeat.npy); if it has more than G, its last windows are dropped (counted
in the log). Writes <split>_G<g>.npy and the same sidecars (.orig .use .rowidx .prov .lin .ood .ind .repeat).
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--split", required=True); ap.add_argument("--g", type=int, required=True)
    a = ap.parse_args()
    d = Path(a.dir); G = a.g; s = a.split
    inds = pd.read_csv(d / f"{s}.individuals.tsv", sep="\t")
    sel, rep = [], []
    for w0, n in zip(inds.first_window, inds.windows):
        idx = np.resize(np.arange(n), G) + w0
        sel.append(idx); rep.append(np.arange(G) >= n)
    sel = np.concatenate(sel); rep = np.concatenate(rep)
    dropped = int(np.clip(inds.windows - G, 0, None).sum()); repeated = int(rep.sum())
    out = f"{s}_G{G}"
    for suf in ["", ".orig", ".use", ".rowidx", ".prov", ".lin", ".ood", ".ind"]:
        X = np.load(d / f"{s}{suf}.npy", mmap_mode="r")
        Y = np.lib.format.open_memmap(d / f"{out}{suf}.npy", mode="w+", dtype=X.dtype, shape=(len(sel),) + X.shape[1:])
        for i in range(0, len(sel), 4096):
            Y[i:i + 4096] = X[sel[i:i + 4096]]
        del Y
    np.save(d / f"{out}.repeat.npy", rep)
    np.save(d / f"{out}.src_window.npy", sel.astype(np.int64))
    print(f"{out}: {len(inds)} individuals x {G} = {len(sel)} windows; repeated windows {repeated} "
          f"({100 * repeated / len(sel):.1f}%), dropped windows {dropped} ({100 * dropped / inds.windows.sum():.1f}%)")


if __name__ == "__main__":
    main()
