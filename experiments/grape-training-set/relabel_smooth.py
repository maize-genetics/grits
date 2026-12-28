"""Smoothed out-of-panel relabel: variant heldout30s (beside heldout30, which is left unchanged).

  relabel_smooth.py --plan heldout_plan.tsv --inds-dir individuals --identity template_identity.npy --out relabel_smooth.tsv
                    [--tol 0.01] [--switch 3.0] [--workers 12]

hide_accession.py relabels each row whose true founder is hidden to the closest visible founder AT THAT MARKER
(ties -> MATCH, then lowest index), so the stand-in founder flips from marker to marker (~30 label switches per
chromosome per parent). Here the stand-in is chosen as a PATH: for each haplotype column and each run of
consecutive rows (same contig) whose true founder is hidden, a Viterbi over the visible founders with
  emission  W*(identity - best identity at the row's marker) if identity >= best - tol, else -inf
            (+0.01 if the founder MATCHes the row; a marker without a hidden template: 0 for every founder)
  switch    -S per change of stand-in founder
picks the path with the fewest changes among near-best founders. Everything else in matrix_heldout.npz (evidence,
merged rows, ood, hidden_cols, orig_row) is copied unchanged; only labels differ. Writes <ind>/matrix_heldout_s.npz.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

K = 61
W = 100.0
A = None


def init(identity, tol, sw):
    global IDT, TOL, SW
    IDT = np.load(identity, mmap_mode="r"); TOL = tol; SW = sw


def viterbi(E):
    n, F = E.shape
    d = E[0].copy(); bp = np.zeros((n, F), np.int64)
    for t in range(1, n):
        j = int(np.argmax(d)); stay = d; move = d[j] - SW
        bp[t] = np.where(stay >= move, np.arange(F), j)
        d = np.maximum(stay, move) + E[t]
    path = np.zeros(n, np.int64); path[-1] = int(np.argmax(d))
    for t in range(n - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path


def pair_switches(lab, contig):
    lo, hi = np.minimum(lab[:, 0], lab[:, 1]), np.maximum(lab[:, 0], lab[:, 1])
    p = lo * 1000 + hi; ok = (lab >= 0).all(1)
    p, c = p[ok], contig[ok]
    return int(((p[1:] != p[:-1]) & (c[1:] == c[:-1])).sum())


def run(job):
    sample, d = job
    d = Path(d)
    z = dict(np.load(d / "matrix_heldout.npz")); z0 = np.load(d / "matrix.npz")
    hid = z["hidden_cols"].astype(np.int64); vis = np.setdiff1d(np.arange(K), hid)
    true = z0["labels"][z["orig_row"]].astype(np.int64)
    old = z["labels"].astype(np.int64); new = old.copy()
    order = np.lexsort((z["bin"], z["contig"]))
    tern = z["tern"]
    for c in range(2):
        hrow = (z["ood"] >> c) & 1
        o = order
        seg_start = 0
        runs = []
        cur = []
        for k, r in enumerate(o):
            if hrow[r] and (not cur or z["contig"][r] == z["contig"][cur[-1]]):
                cur.append(r)
            else:
                if cur: runs.append(cur)
                cur = [r] if hrow[r] else []
        if cur: runs.append(cur)
        for rr in runs:
            rr = np.array(rr)
            E = np.zeros((len(rr), len(vis)))
            for t, r in enumerate(rr):
                m = int(z["marker"][r]); hh = int(true[r, c])
                if m < 0 or hh not in hid:
                    continue
                idt = np.asarray(IDT[m, hh, vis], dtype=np.float64)
                if (idt >= 0).any():
                    best = idt.max()
                    E[t] = np.where(idt >= best - TOL, W * (idt - best), -np.inf)
                E[t] += 0.01 * (tern[r, vis] == 1)
            new[rr, c] = vis[viterbi(E)]
    ct = z["contig"][order]
    nchr = len(np.unique(z["contig"]))
    hidden_rows = z["ood"] > 0
    z["labels"] = new.astype(np.int8)
    np.savez_compressed(d / "matrix_heldout_s.npz", **z)
    same = lambda a, b: (a == b)
    return dict(sample=sample, chromosomes=nchr,
                sw_true_unhidden=pair_switches(true[order], ct) / nchr / 2,
                sw_old_relabel=pair_switches(old[order], ct) / nchr / 2,
                sw_smoothed=pair_switches(new[order], ct) / nchr / 2,
                hidden_cells=int(((z["ood"] & 1) > 0).sum() + ((z["ood"] & 2) > 0).sum()),
                cells_changed=int((new != old).sum()),
                new_identity_loss=float(np.mean([0.0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--inds-dir", required=True)
    ap.add_argument("--identity", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.01); ap.add_argument("--switch", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    p = pd.read_csv(a.plan, sep="\t"); p = p[p.hidden.notna()]
    jobs = [(s, str(Path(a.inds_dir) / s)) for s in p["sample"]]
    if a.limit: jobs = jobs[:a.limit]
    with Pool(a.workers, initializer=init, initargs=(a.identity, a.tol, a.switch)) as pool:
        res = pool.map(run, jobs, chunksize=4)
    df = p[["sample", "split", "cross", "hidden"]].merge(pd.DataFrame(res), on="sample")
    df.drop(columns=["new_identity_loss"]).to_csv(a.out, sep="\t", index=False, float_format="%.3f")
    print(f"{len(df)} individuals; label switches per chromosome per parent, mean (median): "
          f"true unhidden {df.sw_true_unhidden.mean():.2f} ({df.sw_true_unhidden.median():.2f}), "
          f"old relabel {df.sw_old_relabel.mean():.2f} ({df.sw_old_relabel.median():.2f}), "
          f"smoothed {df.sw_smoothed.mean():.2f} ({df.sw_smoothed.median():.2f}); "
          f"hidden label cells changed {df.cells_changed.sum() / df.hidden_cells.sum():.3f}")
    print(df.groupby("split")[["sw_true_unhidden", "sw_old_relabel", "sw_smoothed"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
