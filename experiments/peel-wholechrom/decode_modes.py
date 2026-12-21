"""Decode prepared grape inputs (grape_prepare.py + ropebwt_npy_to_matrix.py) in the four decode-mode arms, loading
the model once. Same call as grape/pilot1_decode/scripts/grape_decode.py (route=True, knockout="homoroute",
preset "placedfix_hetdel_hs_peel"); the arms differ only in decode mode and the peel second pass:
  win      REMOVED 2026-12-21 (per-window decode; GRITS decodes whole chromosomes only): stops with an error
  winpeel  REMOVED 2026-12-21 (per-window decode): stops with an error
  wc       decode="wholechrom" (one Viterbi per chromosome), preset without peel
  wcpeel   decode="wholechrom" + peel on the whole-chromosome lattice (peel_decode_wholechrom)
  wcgap    wc + distance-aware switch cost xo_gap=--xo-gap bp (default 77563)
All other settings (del_rho, router threshold, hap_switch levels, founders offered) are identical across arms.

  decode_modes.py REPO CKPT OUT_ROOT LIST [--arms win,winpeel,wc,wcpeel] [--map-calls] [--bed] [--batch 64]
LIST: tab-separated "tag<TAB>input_dir" lines. Writes OUT_ROOT/<arm>/<tag>/{calls.tsv, decode_summary.txt, decode.log,
[map_calls.tsv], [bed/]} + input symlinks, and appends one line per decode to OUT_ROOT/timing.tsv (seconds, peak
torch-allocated GPU memory). Skips decodes whose calls.tsv exists."""
import argparse, contextlib, io, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("ckpt"); ap.add_argument("out"); ap.add_argument("list")
ap.add_argument("--arms", default="wc,wcpeel"); ap.add_argument("--map-calls", action="store_true")
ap.add_argument("--bed", action="store_true"); ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--xo-gap", type=float, default=77563.0, help="xo_gap (bp) of the wcgap arm")
ap.add_argument("--hapfactor", action="store_true", help="exact factorised pair decode (hap_decode mode factor)")
a = ap.parse_args()
REPO = Path(a.repo); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, infer_real_founder_pairs, INFERENCE_PRESETS
if set(a.arms.split(",")) & {"win", "winpeel"}:   # removed 2026-12-21 (whole chromosome only)
    from python.crf.train_diploid_indel import per_window_removed
    sys.exit(str(per_window_removed("arms win / winpeel (per-window decode)")))
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = GRITSCRFDiploidIndel.load_from_checkpoint(a.ckpt, map_location=dev, strict=False).eval().to(dev)
K = int(model.num_parents); BIN = 256
INPUTS = ("windowed.npy", "map.tsv", "all_founders.txt", "window_founders.npy")
PRESET = "placedfix_hetdel_hs_peel"
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
tim = out / "timing.tsv"
if not tim.exists():
    tim.write_text("tag\tarm\tseconds\tpeak_alloc_MB\tpeak_reserved_MB\twindows\trows_called\tdevice\n")
jobs = [l.rstrip("\n").split("\t") for l in open(a.list) if l.strip()]
for tag, src in jobs:
    src = Path(src)
    arms = [x for x in a.arms.split(",") if not (out / x / tag / "calls.tsv").exists()]
    if not arms:
        continue
    data = np.load(src / "windowed.npy"); m0 = pd.read_csv(src / "map.tsv", sep="\t")
    allnames = [l.strip() for l in open(src / "all_founders.txt")]
    wf = np.load(src / "window_founders.npy")
    n_real = wf.shape[1]
    if n_real < K:                                              # pad with null founders (as grape_decode.py)
        n = n_real; shp = data.shape[:2] + (K - n,)
        tern, lab, dist, cnt = data[..., :n], data[..., n:n + 2], data[..., n + 2:2 * n + 2], data[..., 2 * n + 2:]
        lab = np.where(lab >= n, K, lab).astype(data.dtype)
        data = np.concatenate([tern, np.zeros(shp, data.dtype), lab, dist, np.full(shp, -1, data.dtype), cnt,
                               np.zeros(shp, data.dtype)], axis=2)
    N, T = data.shape[:2]
    assert wf.shape[0] == N and N * T == len(m0)
    cid = {c: i for i, c in enumerate(dict.fromkeys(m0.contig))}
    row_bin = (m0.bin.to_numpy(np.int64) * BIN + (m0.contig.map(cid).to_numpy(np.int64) << 40)).reshape(N, T)
    own = (m0.use.to_numpy() == 1).reshape(N, T)
    wn = np.arange(len(m0)) // T
    for arm in arms:
        kw = dict(device=dev, batch_size=a.batch, route=True, row_bin=row_bin, knockout="homoroute")
        pr = dict(INFERENCE_PRESETS[PRESET])
        if arm in ("win", "wc", "wcgap"):
            pr.pop("peel")
        if arm in ("wc", "wcpeel", "wcgap"):
            kw.update(decode="wholechrom", own=own)
        if arm == "wcgap":
            kw["xo_gap"] = a.xo_gap
        kw.update(pr)
        if a.hapfactor:
            kw["hap_decode"] = dict(mode="factor")
        od = out / arm / tag; od.mkdir(parents=True, exist_ok=True)
        for f in INPUTS:
            if not (od / f).exists():
                (od / f).symlink_to(src / f)
        if dev == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            lo, hi = infer_real_founder_pairs(model, data, K, **kw)
        if dev == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        pa = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
        pres = torch.cuda.max_memory_reserved() / 2**20 if dev == "cuda" else 0
        (od / "decode.log").write_text(log.getvalue())
        m = m0.copy()
        m["p1"], m["p2"] = lo.reshape(-1).astype(int), hi.reshape(-1).astype(int)
        fnames = np.array(allnames + ["NA"], dtype=object)
        wfx = np.concatenate([wf, np.full((N, 1), len(allnames))], 1)          # NA column for pad / null founders
        p1c, p2c = np.minimum(m.p1.to_numpy(), n_real), np.minimum(m.p2.to_numpy(), n_real)
        m["f1"], m["f2"] = fnames[wfx[wn, p1c]], fnames[wfx[wn, p2c]]
        if a.map_calls:
            m.to_csv(od / "map_calls.tsv", sep="\t", index=False)
        c = m[m.use == 1].sort_values(["contig", "bin", "src_row"]).copy()
        ok = (c.p1 < n_real) & (c.p2 < n_real)
        c["parent1"], c["parent2"] = c.f1, c.f2
        c["pos"] = c.bin * BIN
        c[["contig", "pos", "src_row", "parent1", "parent2"]].to_csv(od / "calls.tsv", sep="\t", index=False)
        lines = [l.strip() for l in log.getvalue().splitlines() if l.strip().startswith("route:")][:1] or ["route: (not reported)"]
        if a.bed:
            from src.python.bed_io.bed import output_collapse_bed
            (od / "bed").mkdir(exist_ok=True)
            for contig, x in c[ok].groupby("contig", sort=False):
                rows = pd.DataFrame({"chrom": contig, "start": x.pos, "end": x.pos + 1, "parent1": x.parent1,
                                     "parent2": x.parent2, "row": np.arange(len(x))})
                output_collapse_bed(rows, str(od / "bed" / f"{tag}_{contig}_imputed.bed"), fill_switch_gaps=True)
        lines += [l.strip() for l in log.getvalue().splitlines() if l.strip().startswith(("peel:", "hap_switch:", "xo_gap:"))]
        lines.append(f"uncalled rows: {int((~ok).sum())}; windows {N}; arm {arm}; decode seconds {sec:.1f} on {dev}; "
                     f"peak GPU allocated {pa:.0f} MB")
        (od / "decode_summary.txt").write_text("\n".join(lines) + "\n")
        with open(tim, "a") as fh:
            fh.write(f"{tag}\t{arm}\t{sec:.2f}\t{pa:.0f}\t{pres:.0f}\t{N}\t{len(c)}\t{dev}\n")
        print(tag, arm, f"{sec:.1f}s", f"{pa:.0f}MB", flush=True)
