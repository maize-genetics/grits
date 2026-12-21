"""Simulated whole-genome test individuals, four decode-mode arms (win, winpeel, wc, wcpeel; see decode_modes.py),
plus wcgap = wc with the distance-aware switch cost xo_gap=--xo-gap bp (default 77563).

Copy of grape-wgs-sim/eval_wgs.py (branch local/grape-wgs-sim, commit 94818f9) for --source chroms, with scoring
unchanged, the model loaded once, each individual encoded once and decoded in every arm:
  eval_wgs_modes.py OUT_DIR IND_DIR [IND_DIR ...] --ckpt CKPT --repo REPO [--arms win,winpeel,wc,wcpeel]
The individual's kept whole chromosomes (chroms.npz) are cut into 512-row windows that end on the last row; the
window arms decode the windows independently (scored on each row's owning window), the whole-chromosome arms decode
one path per chromosome (own = owning rows). Measures (per individual, written to OUT_DIR/<arm>/scores.tsv):
  hap_acc (by founder name), acc_acc (accession), hap_tie (identical evidence counts as right), pair_exact,
  sw_called / sw_true (founder-pair changes per chromosome per parent; called / labels), seconds, peak GPU MB.
"""
import argparse, contextlib, io, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd, torch

GRAPE = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape")
K, W, BIN = 61, 512, 256
NAMES = pd.read_csv(GRAPE / "training_pilot/calibration/founders.tsv", sep="\t").sort_values("index").founder.tolist()
ACC = np.array([n.rsplit("-hap", 1)[0] for n in NAMES] + ["NA"])


def windows_from_chroms(z):
    raw, cn, b = z["raw"], z["contig"], z["bin"]
    blocks, meta = [], []
    for c in pd.unique(cn):
        idx = np.flatnonzero(cn == c)
        n = len(idx)
        if n < W:
            continue
        starts = list(range(0, n - W + 1, W))
        if starts[-1] != n - W:
            starts.append(n - W)
        done = 0
        for j, s in enumerate(starts):
            nxt = starts[j + 1] if j + 1 < len(starts) else n
            hi = n if j + 1 == len(starts) else (s + W + nxt) // 2
            use = (np.arange(s, s + W) >= done) & (np.arange(s, s + W) < hi); done = hi
            blocks.append(idx[s:s + W]); meta.append((c, s, use))
    return blocks, meta, raw, b


def encode(n2m, raw):
    """raw [n*512, 185] int32 rows of n windows -> [n,512,185] via the shared converter (as wgs_individual.encode)."""
    nw = len(raw) // W
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        np.save(td / "raw.npy", raw)
        pd.DataFrame({"row": np.arange(len(raw)), "contig": np.repeat([f"w{i}" for i in range(nw)], W),
                      "bin": np.zeros(len(raw), int)}).to_csv(td / "raw.npy.bins.tsv", sep="\t", index=False)
        argv = sys.argv
        sys.argv = ["n2m", "--anchor-dist-npy", "--emit-read-counts", "--num-parents", str(K), "--window-size", str(W),
                    "--npy", str(td / "raw.npy"), "--bins", str(td / "raw.npy.bins.tsv"), "--out", str(td / "win.npy")]
        with contextlib.redirect_stdout(io.StringIO()):
            n2m.main()
        sys.argv = argv
        X = np.load(td / "win.npy")
    assert X.shape == (nw, W, 3 * K + 2), X.shape
    return X


def score(X, lo, hi, div, contig, use):
    lab = X[:, :, K:K + 2].astype(np.int64)
    p = np.stack([lo, hi], -1).astype(np.int64)
    ok = (lab < K).all(-1) & use
    la, lb = lab[..., 0], lab[..., 1]
    pa, pb = p[..., 0], p[..., 1]
    s1 = (pa == la).astype(int) + (pb == lb).astype(int)
    s2 = (pa == lb).astype(int) + (pb == la).astype(int)
    hap = np.maximum(s1, s2)
    A = ACC[np.clip(la, 0, K)]; B = ACC[np.clip(lb, 0, K)]
    PA = ACC[np.clip(pa, 0, K)]; PB = ACC[np.clip(pb, 0, K)]
    accs = np.maximum((PA == A).astype(int) + (PB == B), (PA == B).astype(int) + (PB == A))
    tern = X[:, :, :K]
    ev = lambda g: tern[np.arange(len(tern))[:, None], np.arange(tern.shape[1])[None, :], np.clip(g, 0, K - 1)]
    tie1 = (ev(pa) == ev(la)).astype(int) + (ev(pb) == ev(lb)).astype(int)
    tie2 = (ev(pa) == ev(lb)).astype(int) + (ev(pb) == ev(la)).astype(int)
    tie = np.maximum(np.maximum(tie1, tie2), hap)
    n = max(1, ok.sum())
    swc = swt = nchr = 0
    for c in pd.unique(contig[:, 0]):
        m = contig[:, 0] == c
        fl = lambda v: v[m][use[m]]
        cp = np.sort(np.stack([fl(pa), fl(pb)], -1), -1); ct = np.sort(np.stack([fl(la), fl(lb)], -1), -1)
        swc += int((cp[1:] != cp[:-1]).any(-1).sum()); swt += int((ct[1:] != ct[:-1]).any(-1).sum()); nchr += 1
    dv = ok & (div > 0)
    return dict(rows=int(ok.sum()), hap_acc=float(hap[ok].sum() / (2 * n)), acc_acc=float(accs[ok].sum() / (2 * n)),
                hap_tie=float(tie[ok].sum() / (2 * n)), pair_exact=float((hap[ok] == 2).mean()),
                div_rows=float((div[ok] > 0).mean()),
                hap_acc_div=float(hap[dv].sum() / max(1, 2 * dv.sum())) if dv.any() else None,
                sw_called=swc / max(1, nchr) / 2, sw_true=swt / max(1, nchr) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("inds", nargs="+")
    ap.add_argument("--ckpt", required=True); ap.add_argument("--repo", required=True)
    ap.add_argument("--arms", default="wc,wcpeel"); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--xo-gap", type=float, default=77563.0, help="xo_gap (bp) of the wcgap arm")
    ap.add_argument("--save-calls", action="store_true", help="also write <arm>/<sample>.calls.npz (lo, hi, use)")
    ap.add_argument("--hapfactor", action="store_true", help="exact factorised pair decode (hap_decode mode factor)")
    ap.add_argument("--pool", type=int, default=1, help="with --hapfactor: decode the whole-chromosome arms of this "
                    "many individuals together (hap_decode_wholechrom_multi; same calls); seconds = block time / n")
    a = ap.parse_args()
    sys.path.insert(0, a.repo); sys.path.insert(0, str(Path(a.repo) / "src"))
    from python.crf.train_diploid_indel import (GRITSCRFDiploidIndel, infer_real_founder_pairs, INFERENCE_PRESETS,
                                                hap_decode_wholechrom_multi)
    from python.crf import ropebwt_npy_to_matrix as n2m
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = GRITSCRFDiploidIndel.load_from_checkpoint(a.ckpt, map_location=dev, strict=False).eval().to(dev)
    out = Path(a.out); arms = a.arms.split(",")
    if set(a.arms.split(",")) & {"win", "winpeel"}:   # removed 2026-12-21 (whole chromosome only)
        from python.crf.train_diploid_indel import per_window_removed
        sys.exit(str(per_window_removed("arms win / winpeel (per-window decode)")))
    for arm in arms:
        (out / arm).mkdir(parents=True, exist_ok=True)
    rows = {arm: [] for arm in arms}
    done = {arm: set() for arm in arms}
    for arm in arms:                                    # resume: keep finished individuals
        f = out / arm / "scores.tsv"
        if f.exists():
            x = pd.read_csv(f, sep="\t", keep_default_na=False)
            rows[arm] = x.to_dict("records"); done[arm] = set(x["sample"])
    pooled = [x for x in arms if x in ("wc", "wcpeel", "wcgap") and a.hapfactor and a.pool > 1]

    def kwargs(arm, row_bin, use):
        kw = dict(device=dev, batch_size=a.batch, route=True, row_bin=row_bin, knockout="homoroute")
        pr = dict(INFERENCE_PRESETS["placedfix_hetdel_hs_peel"])
        if arm in ("win", "wc", "wcgap"):
            pr.pop("peel")
        if arm in ("wc", "wcpeel", "wcgap"):
            kw.update(decode="wholechrom", own=use)
        if arm == "wcgap":
            kw["xo_gap"] = a.xo_gap
        kw.update(pr)
        if a.hapfactor:
            kw["hap_decode"] = dict(mode="factor")
        return kw

    def record(arm, ind, lo, hi, sec, peak, log, pool_n=1):
        st, X, div, contig, use = ind
        (out / arm / f"{st['sample']}.decode.log").write_text(log)
        if a.save_calls:
            np.savez_compressed(out / arm / f"{st['sample']}.calls.npz", lo=lo, hi=hi, use=use)
        r = dict(sample=st["sample"], depth=st["depth"], cross=st["cross"], diverged=st["diverged"],
                 n_crossovers=st["n_crossovers"], arm=arm, router_hybrid="hybrid=True" in log,
                 peel_applied="peel: hybrid ->" in log, windows=len(X), seconds=round(sec, 2),
                 peak_alloc_MB=round(peak), pooled_with=pool_n, **score(X, lo, hi, div, contig, use))
        rows[arm].append(r)
        print(json.dumps(r), flush=True)
        pd.DataFrame(rows[arm]).to_csv(out / arm / "scores.tsv", sep="\t", index=False)

    def timed(fn):
        if dev == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = fn()
        if dev == "cuda":
            torch.cuda.synchronize()
        return res, time.time() - t0, (torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0)

    paths = list(map(Path, a.inds))
    for b0 in range(0, len(paths), max(1, a.pool)):
        block = []
        for d in paths[b0:b0 + max(1, a.pool)]:
            st = json.load(open(d / "stats.json"))
            if all(st["sample"] in done[arm] for arm in arms):
                continue
            zc = np.load(d / "chroms.npz")
            blocks, meta, raw, b = windows_from_chroms(zc)
            if not blocks:
                continue
            X = encode(n2m, np.concatenate([raw[bl] for bl in blocks]).astype(np.int32))
            div = np.stack([zc["div"][bl] for bl in blocks])
            contig = np.stack([np.repeat(m[0], W) for m in meta])
            use = np.stack([m[2] for m in meta])
            cid = {c: i for i, c in enumerate(pd.unique([m[0] for m in meta]))}
            row_bin = np.stack([b[bl] for bl in blocks]).astype(np.int64) * BIN + \
                      (np.array([cid[m[0]] for m in meta])[:, None] << 40)
            ind = (st, X, div, contig, use)
            block.append((ind, row_bin))
            for arm in arms:
                if arm in pooled or st["sample"] in done[arm]:
                    continue
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    (lo, hi), sec, peak = timed(lambda: infer_real_founder_pairs(model, X, K, **kwargs(arm, row_bin, use)))
                record(arm, ind, lo, hi, sec, peak, log.getvalue())
        for arm in pooled:
            todo = [(ind, rb) for ind, rb in block if ind[0]["sample"] not in done[arm]]
            if not todo:
                continue
            items, logs = [], []

            def run():
                for (st, X, div, contig, use), rb in todo:
                    log = io.StringIO()
                    with contextlib.redirect_stdout(log):
                        infer_real_founder_pairs(model, X, K, wholechrom_defer=items, **kwargs(arm, rb, use))
                    logs.append(log.getvalue())
                return hap_decode_wholechrom_multi(model, items, dev)
            res, sec, peak = timed(run)
            for (ind, _rb), (lo, hi), log in zip(todo, res, logs):
                record(arm, ind, lo, hi, sec / len(todo), peak, log, pool_n=len(todo))

if __name__ == "__main__":
    main()
