"""Per-row provenance of a simulated individual's refmap matrix, from the reads that built each row.

Each simulated read name is m<marker>:g<template founder>:<kind>:<idx> (see simulate_grape.py). refmap's
--ps4g-per-read file gives every placed read's (contig, position, gameteSet); a matrix row is exactly
(contig, position // 256, gameteSet), so every read is assigned to its row.

row_provenance(map_dir, K=61) -> dict of per-row arrays:
  n_reads          reads in the row (must equal the row's count)
  n_clean          reads copied unchanged from one of the individual's two true templates
  n_seqerr         reads with sequencing errors (substitutions / 1-bp indels)
  n_private        reads from a template carrying the individual's private variant
  n_hop            contamination / index-hop reads (another founder's template)
  n_chim           PCR chimeras between the two true templates
  n_replaced       reads from a haplotype whose template at this marker was replaced by another founder's
  n_offsite        reads whose marker's position is more than 1 kb from the row's position
  n_hapA / n_hapB  reads from hap A's / hap B's template (any errors included; hops and chimeras excluded)
  marker           the marker most reads in the row came from
"""
import gzip
import numpy as np, pandas as pd

BIN = 256


def row_provenance(map_dir, mid, mchrom, K=61):
    from pathlib import Path
    d = Path(map_dir)
    a = np.load(d / "reads.npy")
    bins = pd.read_csv(d / "reads.npy.bins.tsv", sep="\t")
    cnt = a[:, :K]
    keys = {}
    nz = cnt > 0
    for i, (c, b) in enumerate(zip(bins.contig.to_numpy(), bins.bin.to_numpy())):
        keys[(c, int(b), np.flatnonzero(nz[i]).tobytes())] = i
    pr = pd.read_csv(d / "perread.tsv.gz", sep="\t")
    n = len(a)
    out = {k: np.zeros(n, np.int32) for k in ["n_reads", "n_clean", "n_seqerr", "n_private", "n_hop", "n_chim", "n_offsite", "n_hapA", "n_hapB", "n_replaced"]}
    mk = np.full(n, -1, np.int32)
    parts = pr.readName.str.split(":", expand=True)
    marker = parts[0].str[1:].astype(int).to_numpy()
    kind = parts[2].to_numpy()
    rows = np.empty(len(pr), np.int64)
    miss = 0
    for j, (c, p, g) in enumerate(zip(pr.refContig.to_numpy(), pr.refPos.to_numpy(), pr.gameteSet.to_numpy())):
        gs = np.unique(np.array([int(x) for x in g.split(",")], dtype=np.int64)).tobytes()   # a gamete can repeat (two contigs)
        r = keys.get((c, int(p) // BIN, gs), -1)
        rows[j] = r
        miss += r < 0
    if miss:
        raise RuntimeError(f"{d}: {miss} reads did not match a matrix row")
    has = lambda ch: np.array([ch in k for k in kind])
    seqerr, priv, hop, chim, repl = has("s"), has("p"), has("h"), has("c"), has("r")
    clean = ~(seqerr | priv | hop | chim | repl)
    offsite = (mchrom[marker] != pr.refContig.to_numpy()) | (np.abs(mid[marker] - pr.refPos.to_numpy()) > 1000)
    hapA = np.array([k[0] == "a" for k in kind]); hapB = np.array([k[0] == "b" for k in kind])
    for name, flag in [("n_hapA", hapA), ("n_hapB", hapB), ("n_reads", np.ones(len(pr), bool)), ("n_clean", clean), ("n_seqerr", seqerr), ("n_private", priv),
                       ("n_hop", hop), ("n_chim", chim), ("n_replaced", repl), ("n_offsite", offsite)]:
        np.add.at(out[name], rows[flag], 1)
    # majority marker per row
    df = pd.DataFrame({"row": rows, "marker": marker})
    top = df.groupby(["row", "marker"]).size().reset_index(name="n").sort_values("n").drop_duplicates("row", keep="last")
    mk[top.row.to_numpy()] = top.marker.to_numpy()
    out["marker"] = mk
    rc = cnt.max(1)
    if not np.array_equal(rc, out["n_reads"]):
        raise RuntimeError(f"{d}: per-row read counts disagree with the matrix ({int((rc != out['n_reads']).sum())} rows)")
    return out
