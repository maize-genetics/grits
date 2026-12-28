"""Decode prepared grape samples exactly as grape_decode.py (same calls.tsv / bed / decode_summary.txt) and, with
the posterior= option of infer_real_founder_pairs, score every called founder-pair change with the model's own
forward-backward posterior.

  crossover_decode.py REPO CKPT LIST        LIST: lines "IN_DIR<TAB>OUT_DIR"; IN_DIR from grape_prepare.py +
                                            ropebwt_npy_to_matrix.py (windowed.npy, map.tsv, all_founders.txt,
                                            window_founders.npy); IN_DIR is only read.
Env: GRAPE_BATCH (default 64, as grape_decode.py), FLANK_ROWS (default 4).

Posterior = the pass-1 pair lattice (the CRF the Viterbi decodes, before the peel re-decode), evaluated for the
FINAL calls (after peel). For a change between consecutive called rows i (pair A) and i+1 (pair B) on a chromosome,
in the window that reports row i+1 (it always also holds row i; grape windows are mirror-padded or end-aligned):
  leaving founders = A minus B as a multiset; for each, "continues" = the posterior probability that every pair
  state from row i to row i+1 (step) / from i-FLANK to i+1+FLANK (flank, clipped to the window) still holds that
  founder at least as many times as A did. p_change_* = 1 - max over leaving founders of that probability.
  post_left / post_right = posterior marginal of A at row i / of B at row i+1.
  exp_changes_flank = posterior expected number of pair-state changes over the flank steps.
  pass1_change = the pass-1 Viterbi path also changes pair between rows i and i+1 (0 = change added by peel).
Also writes rows_posterior.tsv: per called row, posterior of the called pair and of any pair change to the next
called row (window of the next row), for the missed-change analysis.
"""
import contextlib, io, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

REPO, CKPT, LIST = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, infer_real_founder_pairs, crf_interval_log_prob, _prior_trans
from src.python.bed_io.bed import output_collapse_bed

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = GRITSCRFDiploidIndel.load_from_checkpoint(CKPT, map_location=dev, strict=False).eval().to(dev)
K = int(model.num_parents); BIN = 256
BATCH = int(os.environ.get("GRAPE_BATCH", 64)); FLANK = int(os.environ.get("FLANK_ROWS", 4))


def window_tensors(st, w):
    W = st["windows"][w]
    tv = W["trans_vec"]
    tp = tv[st["newf1"]] + tv[st["newf2"]]
    g = lambda x: None if x is None else x.to(dev)
    return dict(emis=g(W["emis"]), c=g(W["c"]), tp=g(tp), la=g(W["log_alpha"]), lb=g(W["log_beta"]), lz=g(W["log_z"]),
                seg=g(W["seg"]), pass1=W["pass1"].numpy())


def step_change_prob(st, T):
    """[T-1] posterior probability of any pair-state change between rows t and t+1 (pairwise marginal)."""
    nsw, sb = st["nsw"].to(dev), st["stay_bonus"].to(dev)
    stay = (nsw == 0)
    out = np.zeros(T - 1)
    for t in range(T - 1):
        tr = _prior_trans(T_["c"][t + 1].view(1), nsw, sb, T_["tp"].unsqueeze(0),
                          None if T_["seg"] is None else T_["seg"][t + 1].unsqueeze(0))[0]
        ls = T_["la"][t] + torch.diagonal(tr) + T_["emis"][t + 1] + T_["lb"][t + 1] - T_["lz"]
        out[t] = 1.0 - float(torch.exp(torch.logsumexp(ls, 0)).clamp(max=1.0))
    return out


for line in open(LIST):
    if not line.strip():
        continue
    ind, outd = map(Path, line.split())
    outd.mkdir(parents=True, exist_ok=True)
    data = np.load(ind / "windowed.npy"); m = pd.read_csv(ind / "map.tsv", sep="\t")
    allnames = [l.strip() for l in open(ind / "all_founders.txt")]
    wf = np.load(ind / "window_founders.npy")
    n_real = wf.shape[1]
    if n_real < K:
        n = n_real; shp = data.shape[:2] + (K - n,)
        tern, lab, dist, cnt = data[..., :n], data[..., n:n + 2], data[..., n + 2:2 * n + 2], data[..., 2 * n + 2:]
        lab = np.where(lab >= n, K, lab).astype(data.dtype)
        data = np.concatenate([tern, np.zeros(shp, data.dtype), lab, dist, np.full(shp, -1, data.dtype), cnt, np.zeros(shp, data.dtype)], axis=2)
    assert wf.shape[0] == data.shape[0] and data.shape[0] * data.shape[1] == len(m)
    cid = {c: i for i, c in enumerate(dict.fromkeys(m.contig))}
    row_bin = (m.bin.to_numpy(np.int64) * BIN + (m.contig.map(cid).to_numpy(np.int64) << 40)).reshape(data.shape[:2])
    log = io.StringIO(); st = {}
    with contextlib.redirect_stdout(log):
        lo, hi = infer_real_founder_pairs(model, data, K, device=dev, batch_size=BATCH, route=True, row_bin=row_bin,
                                          knockout="homoroute", preset="placedfix_hetdel_hs_peel", posterior=st)
    (outd / "decode.log").write_text(log.getvalue())
    route = [l.strip() for l in log.getvalue().splitlines() if l.strip().startswith("route:")]
    m["p1"], m["p2"] = lo.reshape(-1).astype(int), hi.reshape(-1).astype(int)
    wn = np.arange(len(m)) // data.shape[1]
    m["f1"] = [allnames[wf[w, i]] if i < n_real else "NA" for w, i in zip(wn, m.p1)]
    m["f2"] = [allnames[wf[w, i]] if i < n_real else "NA" for w, i in zip(wn, m.p2)]
    m.to_csv(outd / "map_calls.tsv", sep="\t", index=False)
    c = m[m.use == 1].sort_values(["contig", "bin", "src_row"]).copy()
    ok = (c.p1 < n_real) & (c.p2 < n_real)
    win = c.row.to_numpy() // data.shape[1]
    c["parent1"] = [allnames[wf[w, i]] if i < n_real else "NA" for w, i in zip(win, c.p1)]
    c["parent2"] = [allnames[wf[w, i]] if i < n_real else "NA" for w, i in zip(win, c.p2)]
    c["pos"] = c.bin * BIN
    c[["contig", "pos", "src_row", "parent1", "parent2"]].to_csv(outd / "calls.tsv", sep="\t", index=False)
    (outd / "bed").mkdir(exist_ok=True)
    lines = route[:1] or ["route: (not reported)"]
    for contig, x in c[ok].groupby("contig", sort=False):
        rows = pd.DataFrame({"chrom": contig, "start": x.pos, "end": x.pos + 1, "parent1": x.parent1, "parent2": x.parent2,
                             "row": np.arange(len(x))})
        output_collapse_bed(rows, str(outd / "bed" / f"{outd.name}_{contig}_imputed.bed"), fill_switch_gaps=True)
        lines.append(f"{contig}: {len(x):,} rows called, het fraction {float((x.parent1 != x.parent2).mean()):.3f}")
    lines.append(f"uncalled rows: {int((~ok).sum())}")
    (outd / "decode_summary.txt").write_text("\n".join(lines) + "\n")

    # ---- posterior scores ----
    Tw = data.shape[1]
    tpos = {}                                         # (window, src_row) -> first offset in the window
    for r, s in zip(m.row.to_numpy(), m.src_row.to_numpy()):
        tpos.setdefault((r // Tw, s), r % Tw)
    pi, pj = st["pi"].numpy(), st["pj"].numpy()
    cnt_x = lambda x: (pi == x).astype(int) + (pj == x).astype(int)     # copies of founder x per pair state
    pair_idx = {(a, b): k for k, (a, b) in enumerate(zip(pi, pj))}
    cc = c[ok].reset_index(drop=True)
    win_c = cc.row.to_numpy() // Tw
    stepcache, rowp, chg = {}, [], []
    cur_w = None
    for i in range(len(cc)):
        w = win_c[i]
        if w != cur_w:
            T_ = window_tensors(st, w); cur_w = w
            post = torch.exp(T_["la"] + T_["lb"] - T_["lz"]).cpu().numpy()
            if w not in stepcache:
                stepcache[w] = step_change_prob(st, Tw)
        t1 = tpos[(w, cc.src_row[i])]
        A = (int(cc.p1[i]), int(cc.p2[i]))
        rp = dict(contig=cc.contig[i], pos=int(cc.pos[i]), src_row=int(cc.src_row[i]), post_call=float(post[t1, pair_idx[A]]),
                  p_change_to_next=np.nan)
        if i + 1 < len(cc) and cc.contig[i + 1] == cc.contig[i]:
            wn_ = win_c[i + 1]
            if wn_ != cur_w:
                T_ = window_tensors(st, wn_); cur_w = wn_
                post = torch.exp(T_["la"] + T_["lb"] - T_["lz"]).cpu().numpy()
                if wn_ not in stepcache:
                    stepcache[wn_] = step_change_prob(st, Tw)
            tl, tr_ = tpos.get((wn_, cc.src_row[i])), tpos[(wn_, cc.src_row[i + 1])]
            assert tl is not None and tl < tr_, (outd, i)
            pc = stepcache[wn_]
            rp["p_change_to_next"] = float(1 - np.prod(1 - pc[tl:tr_]))
            B = (int(cc.p1[i + 1]), int(cc.p2[i + 1]))
            if A != B:
                la_ = list(A);
                for x in B:
                    if x in la_: la_.remove(x)
                leaving = sorted(set(la_))
                keep, lost = {}, {}
                allowed = torch.tensor(np.stack([cnt_x(x) >= A.count(x) for x in leaving]), device=dev)
                for nm, (s, e) in (("step", (tl, tr_)), ("flank", (max(0, tl - FLANK), min(Tw - 1, tr_ + FLANK)))):
                    f = lambda s_, e_: torch.exp(crf_interval_log_prob(
                        T_["emis"], T_["c"], st["nsw"].to(dev), st["stay_bonus"].to(dev), T_["tp"], T_["la"], T_["lb"],
                        T_["lz"], s_, e_, allowed, T_["seg"])).clamp(max=1.0)
                    kp, at_s = f(s, e), f(s, s)
                    keep[nm] = float(kp.max())
                    lost[nm] = float((at_s - kp).clamp(min=0).max())
                p1 = T_["pass1"]
                fs, fe = max(0, tl - FLANK), min(Tw - 1, tr_ + FLANK)
                chg.append(dict(contig=cc.contig[i], left_pos=int(cc.pos[i]), right_pos=int(cc.pos[i + 1]),
                                left_src_row=int(cc.src_row[i]), right_src_row=int(cc.src_row[i + 1]),
                                left_pair=f"{cc.parent1[i]}|{cc.parent2[i]}", right_pair=f"{cc.parent1[i + 1]}|{cc.parent2[i + 1]}",
                                p_change_step=1 - keep["step"], p_change_flank=1 - keep["flank"], p_lost_step=lost["step"], p_lost_flank=lost["flank"],
                                post_left=float(post[tl, pair_idx[A]]), post_right=float(post[tr_, pair_idx[B]]),
                                exp_changes_flank=float(pc[fs:fe].sum()),
                                pass1_change=int(p1[tl] != p1[tr_]), pass1_same_right=int(p1[tr_] == pair_idx[B]),
                                window_rows=f"{tl}-{tr_}"))
        rowp.append(rp)
    pd.DataFrame(rowp).to_csv(outd / "rows_posterior.tsv", sep="\t", index=False, float_format="%.6g")
    pd.DataFrame(chg, columns=["contig", "left_pos", "right_pos", "left_src_row", "right_src_row", "left_pair", "right_pair",
                               "p_change_step", "p_change_flank", "p_lost_step", "p_lost_flank", "post_left", "post_right", "exp_changes_flank",
                               "pass1_change", "pass1_same_right", "window_rows"]).to_csv(
        outd / "posterior_changes.tsv", sep="\t", index=False, float_format="%.6g")
    print(outd, lines[0], len(chg), "changes", flush=True)
