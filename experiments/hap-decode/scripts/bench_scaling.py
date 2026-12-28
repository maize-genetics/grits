#!/usr/bin/env python
"""Panel-size scaling benchmark of the diploid decodes (decode-only; checkpoint weights unchanged).

The emE model input of one real row (K0 = 25 founders) is widened to K founders, either with null founders
(tern 0 / dist -1 / count 0, the pipeline's own pad) or with "mosaic duplicates" (each extra founder copies, in
blocks of --block rows, the columns of a randomly chosen real founder, so the extra founders compete with the
real ones). The model is rebuilt at num_parents=K (it has no per-founder parameters; only the K-derived pair
buffers change) and decoded with the canonical infer_real_founder_pairs on a fixed subsample of windows:

  pair      preset placedfix_hetdel_hs_peel (the promoted decode: [B,P,P] transition tensors, P = K(K+1)/2).
            Its pair tables are built here with an exact vectorised builder (checked against build_pair_tables /
            _new_founder_tables at K0); the model's own Python-loop builder time is measured separately.
  factor    ..._hapfactor  (exact pair Viterbi, O(K^2) per row, no [P,P] tensors, no pair tables)
  alt       ..._haptrack   (per-haplotype alternating decode, O(K) per row)
  shortlist ..._hapshort16 (alt + exact pair Viterbi over 16 candidate founders per window)

Per run it records encoder time (pooled-affinity pass + per-batch forward, which for 'pair' also builds the pair
tensors), decode time and peak CUDA memory of each phase, per window, and the extrapolation to the full sample.
One JSON line per run is appended to --out.
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(WT / "experiments/simval-corpus/scripts"))
import python.crf.train_diploid_indel as tdi  # noqa: E402
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, infer_real_founder_pairs  # noqa: E402
import heldout_assembly_eval as hae  # noqa: E402

K0 = 25
K_BUFFERS = {"pi", "pj", "pair_table", "nsw_pair", "homo_mask", "newf1", "newf2"}
PRESETS = {"pair": "placedfix_hetdel_hs_peel", "factor": "placedfix_hetdel_hs_peel_hapfactor",
           "alt": "placedfix_hetdel_hs_peel_haptrack", "shortlist": "placedfix_hetdel_hs_peel_hapshort16"}


def pair_tables_fast(K, device, chunk=2048):
    """Exact vectorised equivalent of build_pair_tables(K) + _new_founder_tables (same order and values)."""
    iu = torch.triu_indices(K, K, device=device)
    pi, pj = iu[0], iu[1]
    P = pi.numel()
    pt = torch.empty(K, K, dtype=torch.long, device=device)
    ar = torch.arange(P, device=device)
    pt[pi, pj] = ar
    pt[pj, pi] = ar
    nsw = torch.empty(P, P, dtype=torch.float32, device=device)
    n1 = torch.empty(P, P, dtype=torch.long, device=device)
    n2 = torch.empty(P, P, dtype=torch.long, device=device)
    c, d = pi.view(1, -1), pj.view(1, -1)                     # destination q = (c, d)
    for s in range(0, P, chunk):
        a, b = pi[s:s + chunk].view(-1, 1), pj[s:s + chunk].view(-1, 1)
        ns = torch.minimum((a != c).long() + (b != d).long(), (a != d).long() + (b != c).long())
        used_a = c == a
        used_b = (c == b) & ~used_a
        cnew = ~((c == a) | (c == b))
        dnew = ~(((d == a) & ~used_a) | ((d == b) & ~used_b))
        kk = torch.full_like(ns, K)
        f1 = torch.where(cnew, c.expand_as(ns), torch.where(dnew, d.expand_as(ns), kk))
        f2 = torch.where(cnew & dnew, d.expand_as(ns), kk)
        z = ns == 0
        nsw[s:s + chunk] = ns.float()
        n1[s:s + chunk] = torch.where(z, kk, f1)
        n2[s:s + chunk] = torch.where(z, kk, f2)
    return pi, pj, pt, nsw, n1, n2


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def build_model(ck, K, device, pair):
    hp = dict(ck["hyper_parameters"])
    hp["num_parents"] = K
    hp["pair_tables"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        m = GRITSCRFDiploidIndel(**hp)
    sd = {n: v for n, v in ck["state_dict"].items() if n not in K_BUFFERS}
    miss, unexp = m.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (miss, unexp)
    m = m.eval().to(device)
    tb = None
    if pair:
        sync(device)
        t0 = time.perf_counter()
        pi, pj, pt, nsw, n1, n2 = pair_tables_fast(K + 1, device)
        sync(device)
        tb = time.perf_counter() - t0
        for n, v in dict(pi=pi, pj=pj, pair_table=pt, nsw_pair=nsw, homo_mask=(pi == pj).float(),
                         newf1=n1, newf2=n2).items():
            m.register_buffer(n, v)
        m.P = pi.numel()
    return m, tb


def widen(data, K, mode, block, seed):
    """[N,T,3*K0+2] -> [N,T,3*K+2]: extra founders = null pads or mosaic duplicates of real founders."""
    N, T, _ = data.shape
    tern, lab, dist, cnt = (data[..., :K0], data[..., K0:K0 + 2], data[..., K0 + 2:2 * K0 + 2],
                            data[..., 2 * K0 + 2:3 * K0 + 2])
    X = K - K0
    if X == 0:
        return data
    if mode == "null":
        et = np.zeros((N, T, X), data.dtype)
        ed = np.full((N, T, X), -1, data.dtype)
        ec = np.zeros((N, T, X), data.dtype)
    else:
        rng = np.random.default_rng(seed)
        nb = (T + block - 1) // block
        src = rng.integers(0, K0, (N, nb, X))
        src = np.repeat(src, block, axis=1)[:, :T]                                   # [N,T,X]
        et = np.take_along_axis(tern, src, 2)
        ed = np.take_along_axis(dist, src, 2)
        ec = np.take_along_axis(cnt, src, 2)
    return np.concatenate([tern, et, lab, dist, ed, cnt, ec], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True, help="row dir with windowed_k25native_wcount.npy + raw.npy.bins.tsv")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--K", type=int, nargs="+", default=[25, 50, 100, 200, 300])
    ap.add_argument("--decoders", nargs="+", default=["alt", "shortlist", "factor", "pair"])
    ap.add_argument("--pad", choices=["null", "mosaic"], default="null")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--windows", type=int, default=512, help="subsample of windows (evenly spaced); 0 = all")
    ap.add_argument("--pair-windows", type=json.loads, default={},
                    help='per-K window cap for the pair decode, e.g. {"200": 16, "300": 4}')
    ap.add_argument("--batch", type=json.loads, default={},
                    help='per-K batch size override, e.g. {"300": 8}; default 256*26/(K+1)')
    ap.add_argument("--pair-batch", type=json.loads, default={}, help="per-K batch size for the pair decode")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = a.device
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    full = np.load(Path(a.row) / "windowed_k25native_wcount.npy", mmap_mode="r")
    Ntot, T = full.shape[0], full.shape[1]
    layout = hae.load_contig_layout(Path(a.row) / "raw.npy.bins.tsv", T, bin_size=256)
    rb_full = np.concatenate([np.asarray(p, np.int64) + (ci << 40) for ci, (_c, p, _n) in enumerate(layout)]
                             ).reshape(Ntot, T)
    for K in a.K:
        for dec in a.decoders:
            nw = a.windows if a.windows else Ntot
            if dec == "pair" and str(K) in a.pair_windows:
                nw = min(nw, int(a.pair_windows[str(K)]))
            # contiguous run from the middle of the sample (window order = genome order)
            s0 = max(0, Ntot // 2 - nw // 2)
            sel = np.arange(s0, min(Ntot, s0 + nw))
            data = widen(np.asarray(full[sel]).astype(np.float32), K, a.pad, a.block, seed=K)
            rb = rb_full[sel]
            bs = int(a.batch.get(str(K), max(4, (256 * 26) // (K + 1))))
            if dec == "pair":
                bs = int(a.pair_batch.get(str(K), bs))
            rec = dict(row=Path(a.row).name, K=K, pad=a.pad, decoder=dec, windows=len(sel), total_windows=Ntot,
                       batch=bs)
            m = None
            try:
                if device == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                m, tb = build_model(ck, K, device, dec == "pair")
                rec["pair_table_build_s"] = None if tb is None else round(tb, 3)
                rec["model_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3) if device == "cuda" else None
                tm = {}
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    lo, hi = infer_real_founder_pairs(m, data, K, device=device, batch_size=bs,
                                                      preset=PRESETS[dec], route=True, row_bin=rb,
                                                      knockout="homoroute", timings=tm)
                sync(device)
                rec["wall_s"] = round(time.perf_counter() - t0, 3)
                rec.update({k: round(v, 4) for k, v in tm.items()})
                enc = tm.get("affinity_s", 0.0) + tm.get("forward_s", 0.0)
                rec["encoder_s_per_window"] = enc / len(sel)
                rec["decode_s_per_window"] = tm.get("decode_s", 0.0) / len(sel)
                rec["full_sample_encoder_s_est"] = round(rec["encoder_s_per_window"] * Ntot, 1)
                rec["full_sample_decode_s_est"] = round(rec["decode_s_per_window"] * Ntot, 1)
                rec["router"] = [l.strip() for l in buf.getvalue().splitlines() if "route:" in l][:1]
                rec["frac_rows_on_added_founder"] = float(((lo >= K0) & (lo < K)).mean() + ((hi >= K0) & (hi < K)).mean()) / 2
                rec["het_frac"] = float((lo != hi).mean())
                rec["status"] = "ok"
                np.savez_compressed(Path(a.out).with_suffix("") .as_posix() + f"__{rec['row']}__K{K}_{a.pad}_{dec}.npz",
                                    lo=lo.astype(np.int16), hi=hi.astype(np.int16), sel=sel)
            except torch.OutOfMemoryError as e:
                rec["status"] = "OOM"
                rec["error"] = str(e).splitlines()[0][:300]
            except RuntimeError as e:
                rec["status"] = "error"
                rec["error"] = str(e).splitlines()[0][:300]
            finally:
                del m
                if device == "cuda":
                    torch.cuda.empty_cache()
            print(json.dumps(rec), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
