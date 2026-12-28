"""Compact one simulated individual after refmap and delete its bulky intermediates.

  package_one.py IND_DIR [--keep-bulky]

IND_DIR has sim/ (truth.bed, marker_truth.tsv, sim.json, reads.fa) and map/ (refmap outputs incl. perread.tsv.gz).
Writes IND_DIR/matrix.npz:
  counts  uint16 [rows,61]  read count per founder (refmap count block, clipped at 65535)
  tern    int8   [rows,61]  ternary block (1 match / 0 diverged / -1 deletion)
  dist    int32  [rows,61]  bp to the founder's nearest lift anchor (-1 none)
  labels  int8   [rows,2]   gA, gB from --label-bed (-1 unlabelled)
  contigs str    [n]        contig names;  contig int8 [rows] index into contigs;  bin int32 [rows]
  n_reads n_clean n_seqerr n_private n_hop n_chim n_offsite n_hapA n_hapB  int32 [rows]  (row_provenance.py)
  marker  int16  [rows]     marker most of the row's reads came from
and IND_DIR/stats.json (matrix + read-level statistics), truth.bed, marker_truth.tsv.gz, sim.json, refmap.log.
The round trip matrix.npz -> reads.npy layout is checked to be exact before anything is deleted.
"""
import argparse, gzip, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from row_provenance import row_provenance
import matrix_stats as ms

K = 61
MARKERS = "/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration/markers.tsv"


def to_raw(z):
    """matrix.npz -> the refmap reads.npy layout [rows, 3K+2] int32 (count | ternary | distance | gA gB)."""
    return np.concatenate([z["counts"].astype(np.int32), z["tern"].astype(np.int32), z["dist"].astype(np.int32),
                           z["labels"].astype(np.int32)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ind"); ap.add_argument("--keep-bulky", action="store_true")
    a = ap.parse_args()
    d = Path(a.ind); mp = d / "map"; sm = d / "sim"
    m = pd.read_csv(MARKERS, sep="\t")
    mid = ((m.start + m.end) // 2).to_numpy(); mc = m.chrom.to_numpy()
    raw = np.load(mp / "reads.npy")
    bins = pd.read_csv(mp / "reads.npy.bins.tsv", sep="\t")
    g = pd.read_csv(mp / "reads.npy.gametes.tsv", sep="\t").sampleName.tolist()
    assert raw.shape[1] == 3 * K + 2 and len(g) == K
    assert raw[:, :K].max(initial=0) <= 65535 and raw[:, 3 * K:].max(initial=0) < 127
    pv = row_provenance(mp, mid, mc, K)
    contigs, cidx = np.unique(bins.contig.to_numpy(), return_inverse=True)
    z = dict(counts=raw[:, :K].astype(np.uint16), tern=raw[:, K:2 * K].astype(np.int8), dist=raw[:, 2 * K:3 * K].astype(np.int32),
             labels=raw[:, 3 * K:].astype(np.int8), contigs=contigs.astype(str), contig=cidx.astype(np.int8),
             bin=bins.bin.to_numpy().astype(np.int32), marker=pv.pop("marker").astype(np.int16),
             **{k: v.astype(np.int32) for k, v in pv.items()})
    np.savez_compressed(d / "matrix.npz", **z)
    zz = np.load(d / "matrix.npz")
    assert np.array_equal(to_raw(zz), raw), "matrix.npz round trip failed"
    assert np.array_equal(zz["contigs"][zz["contig"]], bins.contig.to_numpy()) and np.array_equal(zz["bin"], bins.bin.to_numpy())
    st = ms.matrix_stats(mp, None, ms.marker_index(MARKERS), names=g)
    st.update(ms.read_stats(mp, ms.marker_index(MARKERS)))
    st["rows_without_clean_read"] = float((pv["n_clean"] == 0).mean())
    st["reads_in_rows_without_clean_read"] = float(pv["n_reads"][pv["n_clean"] == 0].sum() / max(1, pv["n_reads"].sum()))
    sj = json.load(open(sm / "sim.json"))
    haps = []
    for p in sj["parents"]:
        haps += [p] if p == "PN40024-T2T" else [p + "-hap1", p + "-hap2"]
    pi = [g.index(h) for h in dict.fromkeys(haps)]
    st["no_parent"] = float((~(raw[:, K:2 * K][:, pi] == 1).any(1)).mean())
    st["sample"] = d.name
    json.dump(st, open(d / "stats.json", "w"), indent=1)
    shutil.copy(sm / "truth.bed", d / "truth.bed")
    shutil.copy(sm / "sim.json", d / "sim.json")
    with open(sm / "marker_truth.tsv", "rb") as fi, gzip.open(d / "marker_truth.tsv.gz", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    shutil.copy(mp / "refmap.log", d / "refmap.log")
    if not a.keep_bulky:
        shutil.rmtree(mp); shutil.rmtree(sm)


if __name__ == "__main__":
    main()
