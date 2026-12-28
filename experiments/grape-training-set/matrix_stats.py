"""Summary statistics of a grape refmap output directory (reads.npy + bins.tsv [+ refmap.tsv.gz]).

  matrix_stats.py DIR [DIR ...] [--parents A1,A2,B1,B2] [--markers markers.tsv] [--reads] [--tsv OUT]

Matrix statistics (the realism targets of the grape training set):
  rows, reads (sum over rows of the row's read count), occupied bins, rows per occupied bin,
  MATCH / DELETION fraction of the ternary block, median founders matching per row,
  share of rows matching <= 2 founders, share of rows where none of --parents matches (no_parent),
  share of rows where neither labelled founder matches (no_label_match; simulated data only),
  share of rows / occupied bins more than 1 kb from any marker (off-target).
With --reads also read-level statistics from refmap.tsv.gz: input reads, status shares, edit-event
shares (0 / 1 / >1 events), share of placed reads more than 1 kb from any marker.
"""
import argparse, gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd

K = 61
BIN = 256


def marker_index(path):
    m = pd.read_csv(path, sep="\t")
    out = {}
    for c, x in m.groupby("chrom"):
        out[c] = (np.sort(x.start.to_numpy()), np.sort(x.end.to_numpy()))
    return out


def dist_to_marker(mi, contig, pos):
    """bp distance from each position to the nearest marker interval on its contig (inf if none)."""
    contig = np.asarray(contig); pos = np.asarray(pos, dtype=np.int64)
    d = np.full(len(pos), np.inf)
    for c in np.unique(contig):
        if c not in mi:
            continue
        s, e = mi[c]
        sel = contig == c
        p = pos[sel]
        j = np.searchsorted(s, p, side="right") - 1              # last start <= p
        dd = np.full(len(p), np.inf)
        ok = j >= 0
        # nearest interval: candidate j (start <= p) and j+1 (start > p); intervals don't overlap much
        dj = np.where(ok, np.maximum(0, p - e[np.clip(j, 0, None)]), np.inf)
        j1 = np.clip(j + 1, 0, len(s) - 1)
        dj1 = np.where(j + 1 < len(s), np.maximum(0, s[j1] - p), np.inf)
        dd = np.minimum(dj, dj1)
        d[sel] = dd
    return d


def matrix_stats(d, parents=None, mi=None, names=None):
    d = Path(d)
    a = np.load(d / "reads.npy")
    bins = pd.read_csv(d / "reads.npy.bins.tsv", sep="\t")
    if names is None:
        g = pd.read_csv(d / "reads.npy.gametes.tsv", sep="\t").sort_values("gameteIndex")
        names = g.sampleName.tolist()
    cnt, tern = a[:, :K], a[:, K:2 * K]
    lab = a[:, 3 * K:3 * K + 2]
    nm = (tern == 1).sum(1)
    ob = bins.groupby(["contig", "bin"]).size()
    r = dict(sample=d.parent.name if d.name == "map" else d.name, rows=len(a), reads=int(cnt.max(1).sum()), occ_bins=len(ob),
             rows_per_bin=len(a) / max(1, len(ob)),
             match=float((tern == 1).mean()), deletion=float((tern == -1).mean()),
             med_match=float(np.median(nm)), le2=float((nm <= 2).mean()))
    if parents:
        pi = [names.index(p) for p in parents]
        r["no_parent"] = float((~(tern[:, pi] == 1).any(1)).mean())
    if (lab >= 0).all(1).any():
        ok = (lab >= 0).all(1)
        la, lb = np.clip(lab[:, 0], 0, K - 1), np.clip(lab[:, 1], 0, K - 1)
        hit = (tern[np.arange(len(a)), la] == 1) | (tern[np.arange(len(a)), lb] == 1)
        r["no_label_match"] = float((~hit[ok]).mean())
        r["labelled"] = float(ok.mean())
    if mi is not None:
        dist = dist_to_marker(mi, bins.contig.to_numpy(), bins.bin.to_numpy() * BIN + BIN // 2)
        off = dist > 1000
        r["offtarget_rows"] = float(off.mean())
        bo = pd.Series(off, index=pd.MultiIndex.from_frame(bins[["contig", "bin"]])).groupby(level=[0, 1]).all()
        r["offtarget_bins"] = int(bo.sum())
        r["ontarget_bins"] = int((~bo).sum())
    return r


def read_stats(d, mi=None):
    d = Path(d)
    cols = [1, 2, 5, 7, 11]   # qlen status refName cL n_ev
    t = pd.read_csv(d / "refmap.tsv.gz", sep="\t", header=None, usecols=cols, names=["qlen", "status", "ref", "cL", "nev"],
                    dtype={"cL": str, "nev": str}, quoting=3)
    n = len(t)
    st = t.status.value_counts(normalize=True)
    nev = pd.to_numeric(t.nev, errors="coerce")
    r = dict(input_reads=n, **{f"st_{k}": float(st.get(k, 0)) for k in ["EXACT", "PLACED", "FILTERED", "MULTI", "UNPLACED"]},
             ev0=float((nev == 0).mean()), ev1=float((nev == 1).mean()), ev_gt1=float((nev > 1).mean()),
             qlen_med=float(t.qlen.median()))
    if mi is not None:
        pl = t[t.status.isin(["EXACT", "PLACED"])]
        contig = pl.ref.str.replace("PN40024-T2T_", "", regex=False).to_numpy()
        pos = pd.to_numeric(pl.cL, errors="coerce").fillna(-1).astype(np.int64).to_numpy()
        dist = dist_to_marker(mi, contig, pos)
        r["placed_offtarget_reads"] = float((dist > 1000).mean())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--parents", default="Vvini-F235-hap1,Vvini-F235-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2")
    ap.add_argument("--markers", default="/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration/markers.tsv")
    ap.add_argument("--reads", action="store_true")
    ap.add_argument("--tsv", default=None)
    a = ap.parse_args()
    mi = marker_index(a.markers) if a.markers else None
    par = a.parents.split(",") if a.parents else None
    out = []
    for d in a.dirs:
        r = matrix_stats(d, par, mi)
        if a.reads and (Path(d) / "refmap.tsv.gz").exists():
            r.update(read_stats(d, mi))
        out.append(r)
    df = pd.DataFrame(out)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(df.round(4).to_string(index=False))
    if a.tsv:
        df.to_csv(a.tsv, sep="\t", index=False, float_format="%.5g")


if __name__ == "__main__":
    main()
