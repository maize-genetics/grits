"""Microbenchmark of the fused factor recursion vs its emission precompute on a random lattice: per-row time."""
import sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "src"), str(R)]
import torch
import python.crf.train_diploid_indel as tdi
from python.crf import wholechrom_fast as wcf
from tests.python.crf.test_wholechrom_fast import _state, _model, _to

K, B, T = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
warps = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [None]
pf, c, valid = _state(B, T, K, 0)
valid[:] = True
pf, c, valid = _to(pf, "cuda"), c.cuda(), valid.cuda()
m = _model(pf)
orig = wcf._warps
for w in warps:
    if w:
        wcf._warps = lambda KB, w=w: w
    for rep in range(2):
        torch.cuda.synchronize(); t0 = time.time()
        tdi.hap_factor_pair_viterbi(m, c, valid=valid)
        torch.cuda.synchronize(); t1 = time.time()
    # emission only
    P = K * (K + 1) // 2
    pi, pj, _ = tdi._pair_index_tables(K, "cuda")
    torch.cuda.synchronize(); t2 = time.time()
    n = wcf._chunk_rows(B, P, T)
    for t0_ in range(1, T, n):
        t1_ = min(T, t0_ + n); nn = t1_ - t0_
        r = {k: v[:, t0_:t1_].reshape(B * nn, *v.shape[2:]) for k, v in tdi._pf_rows(pf).items()}
        tdi._pair_row_emission_r(pf, r, pi.expand(B * nn, P), pj.expand(B * nn, P))
    torch.cuda.synchronize(); t3 = time.time()
    print(f"K={K} B={B} T={T} warps={w}: total {t1-t0:.2f}s = {1e6*(t1-t0)/T:.1f} us/row; emission {t3-t2:.2f}s", flush=True)
