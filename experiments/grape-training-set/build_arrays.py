"""Write the training arrays (+ sidecars) for one split from the per-individual matrix.npz files.

  build_arrays.py --inds inds.tsv --split train --out OUT_DIR [--workers 16]

inds.tsv: columns sample, dir (individual directory with matrix.npz, sim.json), split.
Windows follow pilot1_decode/scripts/grape_prepare.py, with all 61 founders kept (no select-down):
  a contig with < 64 rows is skipped; n < 512 rows -> one window, the rows followed by their mirror image
  (reversed, forward, ...) up to 512; n >= 512 -> windows of 512 every 512 rows plus one ending at the last row.
The flat padded rows are then converted by src/python/crf/ropebwt_npy_to_matrix.py itself (--anchor-dist-npy
--emit-read-counts, window 512), so the layout is exactly ternary(61) | gA gB | distance(61) | count(61), int8.

Outputs are named <prefix>_<inpanel|heldout30>_<split>.* (default prefix grape_rhampseq); below <split> stands
for that name. (N = windows in the split, T = 512, K = 61):
  <split>.npy          [N,T,185] int8   the training matrix
  <split>.orig.npy     [N,T] bool       True = original row; False = mirror copy (n < 512 contigs only)
  <split>.use.npy      [N,T] bool       grape_prepare's "use" mask: each original row exactly once per individual
                                        (overlap between windows of long contigs split at the middle)
  <split>.rowidx.npy   [N,T] int16      row index into the individual's matrix.npz
  <split>.ind.npy      [N] int32        individual index (line in <split>.individuals.tsv)
  <split>.windows.tsv  per-window metadata (so windows from another windowing scheme / data type can be
                       concatenated later): window, individual, sample, contig, window_in_contig, contig_rows,
                       original_rows_in_window, mirror_padded, windowing, data_type, split, variant
  <split>.prov.npy     [N,T] int8       row provenance bits (simulate_alleles.py PROV_* convention), see README
  <split>.lin.npy      [N,T,K] int8     lineage id per founder at the row's marker (identical amplicon template
                                        = same id), for --tie-aware-loss
  <split>.ood.npy      [N,T] int8       all zero: every true founder is in the 61-founder panel
With --variant heldout30 the per-individual matrix_heldout.npz is used where it exists (hide_accession.py) and
the outputs are named <split>_heldout30.*: .ood.npy then marks rows whose true founder is hidden (bit 0 hap A,
bit 1 hap B), .lin.npy gives the hidden columns ids 120/121 (lineage-mates of nothing), and .rowidx.npy indexes
matrix_heldout.npz rows (its orig_row field maps back to matrix.npz).
"""
import argparse, json, os, sys, tempfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))
from python.crf import ropebwt_npy_to_matrix as n2m

K, W, MIN_ROWS = 61, 512, 64
CALIB = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration")
# simulate_alleles.py provenance convention
PROV_OFF_SITE, PROV_BAD_SITE, PROV_DEL_H1, PROV_DEL_H2 = 8, 16, 32, 64


def lineage_table():
    """[M, K] int8: founders whose amplicon template is identical at the marker share an id; a founder with
    no template gets its own id."""
    seqs = {}
    with open(CALIB / "amplicons.fa") as fh:
        name = None
        for line in fh:
            if line[0] == ">":
                name = line[1:].split()[0]
            else:
                m, g = name.split(":"); seqs[(int(m[1:]), int(g[1:]))] = line.strip().upper()
    M = max(m for m, _ in seqs) + 1
    lin = np.zeros((M, K), np.int8)
    for m in range(M):
        ids = {}
        for g in range(K):
            s = seqs.get((m, g))
            key = s if s is not None else f"__missing{g}"
            lin[m, g] = ids.setdefault(key, len(ids))
    return lin


def windows_for(z):
    """List of (contig name, j, sel row indices [W], orig mask [W], use mask [W], contig rows)."""
    out = []
    contig = z["contig"]; names = z["contigs"]
    for ci in np.unique(contig):
        idx = np.flatnonzero(contig == ci)              # matrix rows are contig-then-bin ordered
        n = len(idx)
        if n < MIN_ROWS:
            continue
        if n < W:
            cyc = np.concatenate([np.arange(n), np.arange(n - 1, -1, -1)])
            sel = np.resize(cyc, W)
            orig = np.arange(W) < n
            out.append((names[ci], 0, idx[sel], orig, orig.copy(), n))
        else:
            starts = list(range(0, n - W + 1, W))
            if starts[-1] != n - W:
                starts.append(n - W)
            done = 0
            for j, s in enumerate(starts):
                sel = np.arange(s, s + W)
                nxt = starts[j + 1] if j + 1 < len(starts) else n
                hi = n if j + 1 == len(starts) else (s + W + nxt) // 2
                use = (sel >= done) & (sel < hi); done = hi
                out.append((names[ci], j, idx[sel], np.ones(W, bool), use, n))
    return out


VARIANT = None


def mfile(d):
    d = Path(d)
    if VARIANT == "heldout30" and (d / "matrix_heldout.npz").exists():
        return d / "matrix_heldout.npz"
    if VARIANT == "heldout30s" and (d / "matrix_heldout_s.npz").exists():     # relabel_smooth.py
        return d / "matrix_heldout_s.npz"
    return d / "matrix.npz"


def count_windows(d):
    z = np.load(mfile(d))
    return len(windows_for(z))


def prov_bits(z, rows):
    n = z["n_reads"][rows].astype(np.int64)
    hopchim = (z["n_hop"] + z["n_chim"])[rows]
    a, b = z["n_hapA"][rows], z["n_hapB"][rows]
    kind = (b > a).astype(np.int64)                      # 0 = mostly hap A (gA) reads, 1 = mostly hap B (gB)
    repl = 2 * z["n_replaced"][rows] > n                 # mostly reads from a replaced allele -> kind 4/5
    lab = z["labels"][rows].astype(np.int64)
    tern = z["tern"][rows]
    src = np.where(kind == 1, lab[:, 1], lab[:, 0])
    ok = src >= 0
    src_match = np.zeros(len(rows), bool)
    src_match[ok] = tern[np.flatnonzero(ok), src[ok]] == 1
    bad = (2 * hopchim >= n) | ((z["n_clean"][rows] == 0) & ~src_match & ~repl)
    kind = kind + np.where(repl, 4, 0)
    off = 2 * z["n_offsite"][rows] > n
    p = kind | np.where(off, PROV_OFF_SITE, 0) | np.where(bad, PROV_BAD_SITE, 0)
    for col, bit in ((0, PROV_DEL_H1), (1, PROV_DEL_H2)):
        l = lab[:, col]; okl = l >= 0
        dl = np.zeros(len(rows), bool); dl[okl] = tern[np.flatnonzero(okl), l[okl]] == -1
        p |= np.where(dl, bit, 0)
    return p.astype(np.int8)


def fill(job):
    i, d, w0, paths, lin_tab = job
    z = np.load(mfile(d))
    raw = np.concatenate([z["counts"].astype(np.int32), z["tern"].astype(np.int32), z["dist"].astype(np.int32),
                          z["labels"].astype(np.int32)], axis=1)
    wins = windows_for(z)
    sel = np.concatenate([w[2] for w in wins])
    with tempfile.TemporaryDirectory(dir=paths["tmp"]) as td:
        td = Path(td)
        np.save(td / "raw.npy", raw[sel])
        pd.DataFrame({"row": np.arange(len(sel)), "contig": np.repeat([f"{c}#{j}" for c, j, *_ in wins], W),
                      "bin": z["bin"][sel]}).to_csv(td / "raw.npy.bins.tsv", sep="\t", index=False)
        argv = sys.argv
        sys.argv = ["n2m", "--anchor-dist-npy", "--emit-read-counts", "--num-parents", str(K), "--window-size", str(W),
                    "--npy", str(td / "raw.npy"), "--bins", str(td / "raw.npy.bins.tsv"), "--out", str(td / "win.npy")]
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            n2m.main()
        sys.argv = argv
        win = np.load(td / "win.npy")
    nw = len(wins)
    assert win.shape == (nw, W, 3 * K + 2), win.shape
    # n2m groups by contig name in order of first appearance; our pseudo-contigs are unique and in order
    X = np.lib.format.open_memmap(paths["npy"], mode="r+"); X[w0:w0 + nw] = win; del X
    O = np.lib.format.open_memmap(paths["orig"], mode="r+"); O[w0:w0 + nw] = np.stack([w[3] for w in wins]); del O
    U = np.lib.format.open_memmap(paths["use"], mode="r+"); U[w0:w0 + nw] = np.stack([w[4] for w in wins]); del U
    R = np.lib.format.open_memmap(paths["rowidx"], mode="r+"); R[w0:w0 + nw] = sel.reshape(nw, W).astype(np.int16); del R
    P = np.lib.format.open_memmap(paths["prov"], mode="r+"); P[w0:w0 + nw] = prov_bits(z, sel).reshape(nw, W); del P
    mk = z["marker"][sel].astype(np.int64)
    lin = np.where(mk[:, None] >= 0, lin_tab[np.clip(mk, 0, None)], np.arange(K, dtype=np.int8)[None, :])
    if "hidden_cols" in z.files:
        lin = lin.copy(); lin[:, z["hidden_cols"]] = np.array([120, 121], np.int8)
        D = np.lib.format.open_memmap(paths["ood"], mode="r+"); D[w0:w0 + nw] = z["ood"][sel].reshape(nw, W); del D
    L = np.lib.format.open_memmap(paths["lin"], mode="r+"); L[w0:w0 + nw] = lin.reshape(nw, W, K); del L
    return i, [(c, j, n) for c, j, _, _, _, n in wins]


def _setv(v):
    global VARIANT
    VARIANT = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inds", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--variant", default=None, choices=[None, "heldout30", "heldout30s"])
    ap.add_argument("--prefix", default="grape_rhampseq", help="file prefix; names are <prefix>_<inpanel|heldout30>_<split>.*")
    ap.add_argument("--data-type", default="rhampseq")
    a = ap.parse_args()
    global VARIANT
    VARIANT = a.variant
    inds = pd.read_csv(a.inds, sep="\t")
    inds = inds[inds.split == a.split].reset_index(drop=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".tmp_{a.split}_{a.variant}"; tmp.mkdir(exist_ok=True)
    name = f"{a.prefix}_{a.variant or 'inpanel'}_{a.split}"
    with Pool(a.workers, initializer=_setv, initargs=(a.variant,)) as pool:
        nwin = pool.map(count_windows, inds.dir.tolist())
    inds["windows"] = nwin
    w0 = np.concatenate([[0], np.cumsum(nwin)[:-1]])
    N = int(np.sum(nwin))
    paths = dict(npy=out / f"{name}.npy", orig=out / f"{name}.orig.npy", use=out / f"{name}.use.npy",
                 rowidx=out / f"{name}.rowidx.npy", prov=out / f"{name}.prov.npy", lin=out / f"{name}.lin.npy",
                 tmp=tmp)
    np.lib.format.open_memmap(paths["npy"], mode="w+", dtype=np.int8, shape=(N, W, 3 * K + 2))
    np.lib.format.open_memmap(paths["orig"], mode="w+", dtype=bool, shape=(N, W))
    np.lib.format.open_memmap(paths["use"], mode="w+", dtype=bool, shape=(N, W))
    np.lib.format.open_memmap(paths["rowidx"], mode="w+", dtype=np.int16, shape=(N, W))
    np.lib.format.open_memmap(paths["prov"], mode="w+", dtype=np.int8, shape=(N, W))
    np.lib.format.open_memmap(paths["lin"], mode="w+", dtype=np.int8, shape=(N, W, K))
    np.save(out / f"{name}.ood.npy", np.zeros((N, W), np.int8))
    paths["ood"] = out / f"{name}.ood.npy"
    lin_tab = lineage_table()
    jobs = [(i, d, int(w0[i]), paths, lin_tab) for i, d in enumerate(inds.dir)]
    rows = []
    with Pool(a.workers, initializer=_setv, initargs=(a.variant,)) as pool:
        for i, wins in pool.imap_unordered(fill, jobs, chunksize=4):
            for k, (c, j, n) in enumerate(wins):
                rows.append((int(w0[i]) + k, i, inds["sample"][i], c, j, n))
    np.save(out / f"{name}.ind.npy", np.repeat(np.arange(len(inds), dtype=np.int32), nwin))
    wt = pd.DataFrame(sorted(rows), columns=["window", "individual", "sample", "contig", "window_in_contig", "contig_rows"])
    orig = np.load(paths["orig"], mmap_mode="r")
    wt["original_rows_in_window"] = np.asarray(orig).sum(1)[wt.window.to_numpy()]
    wt["mirror_padded"] = (wt.contig_rows < W).astype(int)
    wt["windowing"] = f"mirror{W}"
    wt["data_type"] = a.data_type
    wt["split"] = a.split
    wt["variant"] = a.variant or "inpanel"
    wt.to_csv(out / f"{name}.windows.tsv", sep="\t", index=False)
    inds.drop(columns=["dir"]).assign(first_window=w0, data_type=a.data_type).to_csv(out / f"{name}.individuals.tsv", sep="\t", index=False)
    tmp.rmdir()
    print(f"{name}: {len(inds)} individuals, {N} windows "
          f"(per individual min {min(nwin)} median {int(np.median(nwin))} max {max(nwin)})", flush=True)


if __name__ == "__main__":
    main()
