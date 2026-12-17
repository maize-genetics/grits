"""Split-half depth test: per arm x depth, founder changes per chromosome, median segment, and half-A vs half-B
agreement on a fixed 10 kb grid; plus a model-free read-evidence baseline.

  analyze_splithalf.py SAMPLE_DIR INPUTS_DIR FOUNDERS_TSV OUT_TSV [--grid 10000] [--seed 11]
SAMPLE_DIR = <root>/<sample> from run_splithalf.sh (runs/<H>_d<x>/<arm>/calls.tsv + bed/). INPUTS_DIR = split_halves.py
output (read matrices; evidence baseline).

Changes: consecutive called rows of a chromosome (calls.tsv, position order) with different founder pairs (same count
as the earlier switching checks), averaged over halves A and B. Segment = BED segment (median bp, both halves pooled).
Agreement: grid points every GRID bp on chr01-chr19; the call at a point = the BED segment covering it in each half;
points covered in both halves are compared: same haplotype pair (unordered founder pair), same accession pair
(founder names with -hap1/-hap2 removed), shared accession (at least one accession in common). Chance: half B's grid
calls rotated by half the chromosome's grid points (as the earlier checks' shift baseline).
Evidence baseline (no model): per half and grid cell [g, g+GRID), over the read rows of the cell and the chromosome's
25 offered founders, the founder pair covering the most rows with a MATCH (|rows matched by i or j|; ties broken by
the summed MATCH rows of i and j, then at random, independently per half). Cells without a MATCH row are not called.
"""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("sd"); ap.add_argument("inputs"); ap.add_argument("founders"); ap.add_argument("out")
ap.add_argument("--grid", type=int, default=10000); ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--arms", default="std,gap,wc,wcgap"); ap.add_argument("--no-evidence", action="store_true")
a = ap.parse_args()
sd, inp = Path(a.sd), Path(a.inputs)
CHR = [f"chr{i:02d}" for i in range(1, 20)]
acc = lambda n: n.rsplit("-hap", 1)[0]
DEPTHS = ["d0.2", "d1", "d4", "d16", "dfull"]
fby = {l.split("\t")[0]: l.rstrip("\n").split("\t")[1].split(",") for l in open(a.founders)}

def load_bed(d):
    bs = []
    for f in sorted(glob.glob(str(d / "bed" / "*_imputed.bed"))):
        b = pd.read_csv(f, sep="\t", comment="#", header=None, names=["chrom", "start", "end", "parent1", "parent2"])
        bs.append(b[pd.to_numeric(b.start, errors="coerce").notna()])
    b = pd.concat(bs); b["start"] = b.start.astype(int); b["end"] = b.end.astype(int)
    return b[b.chrom.isin(CHR)].sort_values(["chrom", "start"]).reset_index(drop=True)

def grid_calls(bed):
    """{chrom: (grid pos, ok, p1, p2)} on the fixed grid."""
    out = {}
    for ch in CHR:
        b = bed[bed.chrom == ch]
        st, en = b.start.to_numpy(), b.end.to_numpy()
        pos = np.arange(0, (en.max() if len(en) else 0) + a.grid, a.grid)
        k = np.searchsorted(st, pos, side="right") - 1
        ok = (k >= 0) & (pos < en[np.maximum(k, 0)]); k = np.maximum(k, 0)
        out[ch] = (pos, ok, b.parent1.to_numpy()[k].astype(object), b.parent2.to_numpy()[k].astype(object))
    return out

def agree(gA, gB):
    t = dict(n=0, hp=0, ap=0, sa=0, n_s=0, hp_s=0, ap_s=0, sa_s=0)
    for ch in CHR:
        if ch not in gA or ch not in gB: continue
        pa, oa, xa, ya = gA[ch]; pb, ob, xb, yb = gB[ch]
        L = min(len(pa), len(pb)); oa, xa, ya, ob, xb, yb = oa[:L], xa[:L], ya[:L], ob[:L], xb[:L], yb[:L]
        sh = L // 2
        for suf, o2, x2, y2 in (("", ob, xb, yb), ("_s", np.roll(ob, sh), np.roll(xb, sh), np.roll(yb, sh))):
            m = oa & o2
            x1, y1, x2_, y2_ = xa[m], ya[m], x2[m], y2[m]
            h1 = np.where(x1 < y1, x1 + "|" + y1, y1 + "|" + x1); h2 = np.where(x2_ < y2_, x2_ + "|" + y2_, y2_ + "|" + x2_)
            X1, Y1, X2, Y2 = (np.array([acc(v) for v in z], dtype=object) for z in (x1, y1, x2_, y2_))
            p1 = np.where(X1 < Y1, X1 + "|" + Y1, Y1 + "|" + X1); p2 = np.where(X2 < Y2, X2 + "|" + Y2, Y2 + "|" + X2)
            t["n" + suf] += int(m.sum()); t["hp" + suf] += int((h1 == h2).sum()); t["ap" + suf] += int((p1 == p2).sum())
            t["sa" + suf] += int(((X1 == X2) | (X1 == Y2) | (Y1 == X2) | (Y1 == Y2)).sum())
    f = lambda k, n: round(100 * t[k] / max(t[n], 1), 2)
    return dict(grid_points=t["n"], same_accession_pair_pct=f("ap", "n"), shared_accession_pct=f("sa", "n"),
                same_haplotype_pair_pct=f("hp", "n"), chance_same_accession_pair_pct=f("ap_s", "n_s"),
                chance_shared_accession_pct=f("sa_s", "n_s"), chance_same_haplotype_pair_pct=f("hp_s", "n_s"))

def changes(calls):
    c = pd.read_csv(calls, sep="\t", usecols=["contig", "pos", "parent1", "parent2"])
    c = c[c.contig.isin(CHR)]
    n = 0
    for _, x in c.groupby("contig", sort=False):
        p1, p2 = x.parent1.to_numpy(), x.parent2.to_numpy()
        n += int(((p1[1:] != p1[:-1]) | (p2[1:] != p2[:-1])).sum())
    return n / c.contig.nunique(), len(c)

def evidence_calls(h, dep, rng):
    p = inp / f"{h}_{dep}"
    arr = np.load(p / "reads.npy", mmap_mode="r")
    g = pd.read_csv(p / "reads.npy.gametes.tsv", sep="\t").sort_values("gameteIndex"); names = g.sampleName.tolist(); K = len(names)
    b = pd.read_csv(p / "reads.npy.bins.tsv", sep="\t", usecols=["contig", "bin"])
    out = {}
    for ch, idx in b.groupby("contig", sort=False).indices.items():
        if ch not in CHR: continue
        idx = np.sort(idx); fl = fby[ch]; cols = K + np.array([names.index(x) for x in fl])
        M = (np.asarray(arr[idx[0]:idx[-1] + 1][:, cols]) == 1)
        assert len(M) == len(idx)
        cell = b.bin.to_numpy()[idx] * 256 // a.grid
        keep = M.any(1); M, cell = M[keep].astype(np.float32), cell[keep]
        ncell = int(cell.max()) + 1 if len(cell) else 0
        x1 = np.full(ncell, None, object); x2 = np.full(ncell, None, object); ok = np.zeros(ncell, bool)
        bounds = np.flatnonzero(np.diff(cell)) + 1
        F = len(fl); iu = np.triu_indices(F)
        for s, e in zip(np.r_[0, bounds], np.r_[bounds, len(cell)]):
            Mc = M[s:e]; mi = Mc.sum(0); mij = Mc.T @ Mc
            cov = (mi[:, None] + mi[None, :] - mij)[iu]; tot = (mi[:, None] + mi[None, :])[iu]
            score = cov * 1e6 + tot + rng.random(len(cov)) * 0.5
            k = int(np.argmax(score)); c0 = int(cell[s])
            x1[c0], x2[c0], ok[c0] = fl[iu[0][k]], fl[iu[1][k]], True
        out[ch] = (np.arange(ncell) * a.grid, ok, x1, x2)
    return out

rows = []
for arm in a.arms.split(","):
    for dep in DEPTHS:
        dA, dB = sd / "runs" / f"A_{dep}" / arm, sd / "runs" / f"B_{dep}" / arm
        if not (dA / "calls.tsv").exists() or not (dB / "calls.tsv").exists(): continue
        (cA, nA), (cB, nB) = changes(dA / "calls.tsv"), changes(dB / "calls.tsv")
        bA, bB = load_bed(dA), load_bed(dB)
        seg = pd.concat([bA.end - bA.start, bB.end - bB.start])
        thA = json.load(open(inp / f"A_{dep}" / "thin.json"))
        r = dict(arm=arm, depth=dep[1:], read_depth_x_per_half=round(thA["target_depth_x"], 2), rows_called_A=nA, rows_called_B=nB,
                 changes_per_chrom_A=round(cA, 1), changes_per_chrom_B=round(cB, 1), changes_per_chrom=round((cA + cB) / 2, 1),
                 median_segment_bp=int(seg.median()), **agree(grid_calls(bA), grid_calls(bB)))
        rows.append(r); print(r, flush=True)
if not a.no_evidence:
    for dep in DEPTHS:
        if not (inp / f"A_{dep}").exists(): continue
        rng = np.random.default_rng(a.seed)
        eA, eB = evidence_calls("A", dep, rng), evidence_calls("B", dep, rng)
        thA = json.load(open(inp / f"A_{dep}" / "thin.json"))
        r = dict(arm="evidence", depth=dep[1:], read_depth_x_per_half=round(thA["target_depth_x"], 2), **agree(eA, eB))
        rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False)
print(pd.DataFrame(rows).to_string(index=False))
