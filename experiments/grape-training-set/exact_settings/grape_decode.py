"""Decode prepared grape samples with a GRITS checkpoint (same call as the run-sample skill).
  grape_decode.py REPO CKPT OUT_DIR [OUT_DIR ...] [options]   each OUT_DIR from grape_prepare.py + ropebwt_npy_to_matrix.py
Writes OUT_DIR/calls.tsv (one row per original read-matrix row), bed/<sample>_<chrom>_imputed.bed, decode_summary.txt.

Without options: exactly the earlier decode (512-row windows, preset placedfix_hetdel_hs_peel incl. its peel pass,
route=True, knockout="homoroute", batch 64). The options below are the grape settings of 18 Dec 2026; they need the
GRITS code of branch local/peel-wholechrom (decode="wholechrom" with peel removed, hap_decode factor, xo_gap):
  --decode wholechrom          one Viterbi path per chromosome instead of independent 512-row windows
  --no-peel                    drop the preset's peel second pass (everything else in the preset unchanged)
  --factorised                 exact factorised pair decode (hap_decode mode "factor"; same calls, faster)
  --xo-gap G                   distance-aware switch cost: the model's per-row switch hazard is scaled by gap/G bp
  --xo-gap-min-rows-per-mb D   apply --xo-gap only to samples with at least D called rows per Mb (whole-genome);
                               sparser samples (amplicon) are decoded without it. 0 = every sample.
  --batch B                    windows per encoder batch (default 64; another value can change a few calls)"""
import argparse, contextlib, io, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("repo"); ap.add_argument("ckpt"); ap.add_argument("dirs", nargs="+")
ap.add_argument("--decode", choices=["window", "wholechrom"], default="window")
ap.add_argument("--no-peel", action="store_true")
ap.add_argument("--factorised", action="store_true")
ap.add_argument("--xo-gap", type=float, default=None)
ap.add_argument("--xo-gap-min-rows-per-mb", type=float, default=0.0)
ap.add_argument("--batch", type=int, default=64)
a = ap.parse_args()
REPO, CKPT = Path(a.repo), a.ckpt
NEW = a.decode != "window" or a.no_peel or a.factorised or a.xo_gap is not None
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, infer_real_founder_pairs, INFERENCE_PRESETS
from src.python.bed_io.bed import output_collapse_bed
PRESET = "placedfix_hetdel_hs_peel"
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = GRITSCRFDiploidIndel.load_from_checkpoint(CKPT, map_location=dev, strict=False).eval().to(dev)
K = int(model.num_parents); BIN = 256


def called_rows_per_mb(m):
    """Row density of the sample: called rows / summed per-chromosome span (first to last called row)."""
    u = m[m.use == 1]
    g = u.groupby("contig").bin.agg(["min", "max"])
    return len(u) / max(float(((g["max"] - g["min"]) * BIN).sum()) / 1e6, 1e-9)


for d in map(Path, a.dirs):
    data = np.load(d / "windowed.npy"); m = pd.read_csv(d / "map.tsv", sep="\t")
    allnames = [l.strip() for l in open(d / "all_founders.txt")]
    wf = np.load(d / "window_founders.npy")                      # [windows, K] index into allnames
    n_real = wf.shape[1]
    if n_real < K:                                              # small panel: pad with null founders (as decode_sample.py)
        n = n_real; shp = data.shape[:2] + (K - n,)
        tern, lab, dist, cnt = data[..., :n], data[..., n:n + 2], data[..., n + 2:2 * n + 2], data[..., 2 * n + 2:]
        lab = np.where(lab >= n, K, lab).astype(data.dtype)
        data = np.concatenate([tern, np.zeros(shp, data.dtype), lab, dist, np.full(shp, -1, data.dtype), cnt, np.zeros(shp, data.dtype)], axis=2)
    assert wf.shape[0] == data.shape[0] and data.shape[0] * data.shape[1] == len(m)
    cid = {c: i for i, c in enumerate(dict.fromkeys(m.contig))}
    row_bin = (m.bin.to_numpy(np.int64) * BIN + (m.contig.map(cid).to_numpy(np.int64) << 40)).reshape(data.shape[:2])
    if NEW:                                                     # 18-Dec grape settings: preset spelled out, options on top
        kw = dict(device=dev, batch_size=a.batch, route=True, row_bin=row_bin, knockout="homoroute")
        pr = dict(INFERENCE_PRESETS[PRESET])
        if a.no_peel:
            pr.pop("peel")
        kw.update(pr)
        if a.decode == "wholechrom":
            kw.update(decode="wholechrom", own=(m.use.to_numpy() == 1).reshape(data.shape[:2]))
        if a.factorised:
            kw["hap_decode"] = dict(mode="factor")
        dens = called_rows_per_mb(m)
        gap = a.xo_gap if (a.xo_gap is not None and dens >= a.xo_gap_min_rows_per_mb) else None
        if gap is not None:
            kw["xo_gap"] = gap
        setting = (f"decode: {a.decode}, peel {'off' if a.no_peel else 'on'}, "
                   f"{'factorised' if a.factorised else 'full pair lattice'}, batch {a.batch}; "
                   f"{dens:.1f} called rows/Mb -> "
                   + (f"distance-aware switch cost xo_gap={gap:.0f} bp" if gap is not None else "no xo_gap")
                   + (f" (threshold {a.xo_gap_min_rows_per_mb:g} rows/Mb)" if a.xo_gap is not None else ""))
    else:
        kw = dict(device=dev, batch_size=64, route=True, row_bin=row_bin, knockout="homoroute", preset=PRESET)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        lo, hi = infer_real_founder_pairs(model, data, K, **kw)
    (d / "decode.log").write_text(log.getvalue())
    route = [l.strip() for l in log.getvalue().splitlines() if l.strip().startswith("route:")]
    m["p1"], m["p2"] = lo.reshape(-1).astype(int), hi.reshape(-1).astype(int)
    wn = np.arange(len(m)) // data.shape[1]
    m["f1"] = [allnames[wf[w, i]] if i < n_real else "NA" for w, i in zip(wn, m.p1)]
    m["f2"] = [allnames[wf[w, i]] if i < n_real else "NA" for w, i in zip(wn, m.p2)]
    m.to_csv(d / "map_calls.tsv", sep="\t", index=False)
    c = m[m.use == 1].sort_values(["contig", "bin", "src_row"]).copy()
    ok = (c.p1 < n_real) & (c.p2 < n_real)
    win = c.row.to_numpy() // data.shape[1]
    c["parent1"] = [allnames[wf[w, i]] if i < n_real else "NA" for w, i in zip(win, c.p1)]
    c["parent2"] = [allnames[wf[w, i]] if i < n_real else "NA" for w, i in zip(win, c.p2)]
    c["pos"] = c.bin * BIN
    c[["contig", "pos", "src_row", "parent1", "parent2"]].to_csv(d / "calls.tsv", sep="\t", index=False)
    (d / "bed").mkdir(exist_ok=True)
    lines = route[:1] or ["route: (not reported)"]
    if NEW:
        lines.append(setting)
    for contig, x in c[ok].groupby("contig", sort=False):
        rows = pd.DataFrame({"chrom": contig, "start": x.pos, "end": x.pos + 1, "parent1": x.parent1, "parent2": x.parent2,
                             "row": np.arange(len(x))})
        output_collapse_bed(rows, str(d / "bed" / f"{d.name}_{contig}_imputed.bed"), fill_switch_gaps=True)
        lines.append(f"{contig}: {len(x):,} rows called, het fraction {float((x.parent1 != x.parent2).mean()):.3f}")
    lines.append(f"uncalled rows: {int((~ok).sum())}")
    (d / "decode_summary.txt").write_text("\n".join(lines) + "\n")
    print(d.name, lines[0], flush=True)
