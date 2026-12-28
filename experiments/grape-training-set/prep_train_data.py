"""Training input for train_diploid_indel.py: <variant>_train followed by <variant>_validation, each individual
cut or cycled to exactly G windows (as make_fixed_g.py), written to OUT_DIR (the dataset folder is not touched).

  prep_train_data.py ARRAYS_DIR OUT_DIR --variant inpanel --g 24

Writes OUT_DIR/grape_<variant>_trval_G<g>.{npy,lin.npy,prov.npy,ood.npy,orig.npy,repeat.npy,src.tsv} and prints
the --legacy-tail-split fractions that make the validation split exactly the validation file's individuals
(minus its last individual, which becomes the 1-individual "test" split the trainer insists on).
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("arrays"); ap.add_argument("out"); ap.add_argument("--variant", default="inpanel"); ap.add_argument("--g", type=int, default=24)
a = ap.parse_args()
src, out, G = Path(a.arrays), Path(a.out), a.g
out.mkdir(parents=True, exist_ok=True)
sel, rep, meta = {}, {}, []
for sp in ("train", "validation"):
    s = f"grape_rhampseq_{a.variant}_{sp}"
    inds = pd.read_csv(src / f"{s}.individuals.tsv", sep="\t")
    sl, rp = [], []
    for w0, n in zip(inds.first_window, inds.windows):
        sl.append(np.resize(np.arange(n), G) + w0); rp.append(np.arange(G) >= n)
    sel[sp], rep[sp] = np.concatenate(sl), np.concatenate(rp)
    meta.append(pd.DataFrame({"split": sp, "sample": np.repeat(inds["sample"].to_numpy(), G), "src_window": sel[sp]}))
    print(f"{s}: {len(inds)} individuals; windows {inds.windows.sum()} -> {len(sel[sp])}; "
          f"repeated {rep[sp].sum()}, dropped {int(np.clip(inds.windows - G, 0, None).sum())}")
name = f"grape_{a.variant}_trval_G{G}"
n_tot = sum(len(v) for v in sel.values())
for suf in ["", ".lin", ".prov", ".ood", ".orig"]:
    Y = None; o = 0
    for sp in ("train", "validation"):
        X = np.load(src / f"grape_rhampseq_{a.variant}_{sp}{suf}.npy", mmap_mode="r")
        if Y is None:
            Y = np.lib.format.open_memmap(out / f"{name}{suf}.npy", mode="w+", dtype=X.dtype, shape=(n_tot,) + X.shape[1:])
        idx = sel[sp]
        for i in range(0, len(idx), 4096):
            Y[o + i:o + i + len(idx[i:i + 4096])] = X[idx[i:i + 4096]]
        o += len(idx)
    Y.flush(); del Y
np.save(out / f"{name}.repeat.npy", np.concatenate([rep["train"], rep["validation"]]))
pd.concat(meta).to_csv(out / f"{name}.src.tsv", sep="\t", index=False)
n_ind = n_tot // G; n_val = len(sel["validation"]) // G
vf, tf = (n_val - 0.5) / n_ind, 1.5 / n_ind
assert int(n_ind * vf) == n_val - 1 and int(n_ind * tf) == 1
print(f"{name}: {n_ind} individuals x {G}; use --legacy-tail-split --val-frac {vf:.10f} --test-frac {tf:.10f} "
      f"(val = first {n_val - 1} validation individuals, test = the last one)")
