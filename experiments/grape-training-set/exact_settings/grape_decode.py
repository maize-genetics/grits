"""Decode prepared grape samples with the released maize checkpoint (same call as the run-sample skill).
  grape_decode.py REPO CKPT OUT_DIR [OUT_DIR ...]      each OUT_DIR from grape_prepare.py + ropebwt_npy_to_matrix.py
Writes OUT_DIR/calls.tsv (one row per original read-matrix row), bed/<sample>_<chrom>_imputed.bed, decode_summary.txt."""
import contextlib, io, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
REPO, CKPT = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, infer_real_founder_pairs
from src.python.bed_io.bed import output_collapse_bed
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = GRITSCRFDiploidIndel.load_from_checkpoint(CKPT, map_location=dev, strict=False).eval().to(dev)
K = int(model.num_parents); BIN = 256
for d in map(Path, sys.argv[3:]):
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
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        lo, hi = infer_real_founder_pairs(model, data, K, device=dev, batch_size=64, route=True, row_bin=row_bin,
                                          knockout="homoroute", preset="placedfix_hetdel_hs_peel")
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
    for contig, x in c[ok].groupby("contig", sort=False):
        rows = pd.DataFrame({"chrom": contig, "start": x.pos, "end": x.pos + 1, "parent1": x.parent1, "parent2": x.parent2,
                             "row": np.arange(len(x))})
        output_collapse_bed(rows, str(d / "bed" / f"{d.name}_{contig}_imputed.bed"), fill_switch_gaps=True)
        lines.append(f"{contig}: {len(x):,} rows called, het fraction {float((x.parent1 != x.parent2).mean()):.3f}")
    lines.append(f"uncalled rows: {int((~ok).sum())}")
    (d / "decode_summary.txt").write_text("\n".join(lines) + "\n")
    print(d.name, lines[0], flush=True)
