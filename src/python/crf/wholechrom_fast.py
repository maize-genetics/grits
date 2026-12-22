"""Fused GPU row recursions for the whole-chromosome decode (same calls as the torch row steps).

The whole-chromosome Viterbi walks a chromosome's rows in sequence. The torch row steps of
hap_factor_pair_viterbi / hap_slice_viterbi / hap_homo_viterbi (train_diploid_indel.py) launch dozens of small
kernels per row, so a decode of millions of rows is bound by kernel latency. Here each recursion runs as ONE Triton
program per sequence that loops over a chunk of rows with the state in registers; the per-row emissions that do not
depend on the state are computed beforehand by the SAME torch code, many rows at a time.

Exactness: every value the recursion computes uses the same float32 operations in the same order as the torch step
(each torch op rounds separately, so fused multiply-adds are disabled: enable_fp_fusion=False), maxima are exact,
and ties are broken the same way (first index for argmax; the smallest source among equal candidates, _pick). The
backpointers have the torch scan's layout [T-1, B, S], so the same backtrace follows. Tests compare the two paths
on random lattices (tests/python/crf/test_wholechrom_fast.py).

Never a per-window decode: these are row-recursion kernels over whole sequences (see CLAUDE.md, "Decoding
invariant: whole chromosome only").
"""
import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:                    # pragma: no cover
    triton = None

ENABLED = True                         # module switch (tests / benchmarks set it False for the torch reference path
ROW_BYTES = 1 << 26                    # per-chunk budget of the precomputed row emissions (bytes; GPU memory)


_WARNED = []


def available(device):
    """True when the fused recursions run: CUDA device, Triton importable (it ships with the CUDA builds of torch)
    and ENABLED. Otherwise the callers run the torch row steps (same calls, much slower on long chromosomes)."""
    if not ENABLED or torch.device(device).type != "cuda":
        return False
    if triton is None and not _WARNED:
        import warnings
        warnings.warn("Triton is not installed: the whole-chromosome decode runs the slow torch row loop (same calls)")
        _WARNED.append(1)
    return triton is not None


if triton is not None:
    @triton.jit
    def _factor_kernel(E, C, AW, LA, V, DELTA, BP, n, B, K, P, s1, s2, sb,
                       KB: tl.constexpr):
        """One program per sequence b. E [B,n,P], C/AW/V [B,n], LA [B,n,K], DELTA [B,P] (in/out), BP [n,B,P]."""
        b = tl.program_id(0)
        u = tl.arange(0, KB)[:, None]
        v = tl.arange(0, KB)[None, :]
        ok = (u < K) & (v < K)
        lo = tl.minimum(u, v)
        hi = tl.maximum(u, v)
        PT = lo * K - (lo * (lo - 1)) // 2 + (hi - lo)
        PT = tl.where(ok, PT, 0)
        upper = ok & (u <= v)
        ninf = float("-inf")
        BIG = 2147483647
        M = tl.load(DELTA + b * P + PT, mask=ok, other=ninf)
        ar = tl.arange(0, KB)
        for t in range(n):
            ro = b * n + t
            ct = tl.load(C + ro)
            awt = tl.load(AW + ro)
            vt = tl.load(V + ro) != 0
            la_lo = tl.load(LA + ro * K + lo, mask=ok, other=0.0)
            la_hi = tl.load(LA + ro * K + hi, mask=ok, other=0.0)
            e = tl.load(E + ro.to(tl.int64) * P + PT, mask=ok, other=ninf)
            r1, z1 = tl.max(M, axis=1, return_indices=True, return_indices_tie_break_left=True)
            M2 = tl.where(v == z1[:, None], ninf, M)
            r2, z2 = tl.max(M2, axis=1, return_indices=True, return_indices_tie_break_left=True)
            g = tl.max(r1, axis=0)
            # first pair index holding the global max: within founder x's row the pair index grows with z, so
            # it is pt(x, z1[x]) of the rows whose maximum is g
            xa = tl.minimum(ar, z1)
            xb = tl.maximum(ar, z1)
            gi = tl.min(tl.where((ar < K) & (r1 == g), xa * K - (xa * (xa - 1)) // 2 + (xb - xa), BIG), axis=0)
            # A[x, y] = best {x, z} with z != y; rows (u) and columns (v) views
            hit_r = z1[:, None] == v
            A_r = tl.where(hit_r, r2[:, None], r1[:, None])
            Z_r = tl.where(hit_r, z2[:, None], z1[:, None])
            z1c = z1[None, :]
            hit_c = z1c == u
            A_c = tl.where(hit_c, r2[None, :], r1[None, :])
            Z_c = tl.where(hit_c, z2[None, :], z1c)
            ord_ = u <= v
            rx = tl.where(ord_, A_r, A_c)                    # A[lo, hi]
            zx = tl.where(ord_, Z_r, Z_c)
            ry = tl.where(ord_, A_c, A_r)                    # A[hi, lo]
            zy = tl.where(ord_, Z_c, Z_r)
            a1 = tl.minimum(lo, zx)
            b1 = tl.maximum(lo, zx)
            src1 = a1 * K - (a1 * (a1 - 1)) // 2 + (b1 - a1)
            a2 = tl.minimum(hi, zy)
            b2 = tl.maximum(hi, zy)
            src2 = a2 * K - (a2 * (a2 - 1)) // 2 + (b2 - a2)
            nct = -ct
            sb0 = sb * 0.0
            base1 = nct * s1 + sb0
            tr_y = base1 + awt * (la_hi + 0.0)
            tr_x = base1 + awt * (la_lo + 0.0)
            tr2 = (nct * s2 + sb0) + awt * (la_lo + la_hi)
            tr_stay = (nct * 0.0 + sb) + awt * 0.0
            best = M + tr_stay
            src = PT
            c1 = rx + tr_y
            src = tl.where(c1 > best, src1, tl.where(c1 == best, tl.minimum(src, src1), src))
            best = tl.maximum(best, c1)
            c2 = ry + tr_x
            src = tl.where(c2 > best, src2, tl.where(c2 == best, tl.minimum(src, src2), src))
            best = tl.maximum(best, c2)
            c3 = g + tr2
            src = tl.where(c3 > best, gi, tl.where(c3 == best, tl.minimum(src, gi), src))
            best = tl.maximum(best, c3)
            M = tl.where(vt, tl.where(ok, e + best, ninf), M)
            src = tl.where(vt, src, PT)
            tl.store(BP + (t * B + b).to(tl.int64) * P + PT, src.to(BP.dtype.element_ty), mask=upper)
        tl.store(DELTA + b * P + PT, M, mask=upper)

    @triton.jit
    def _homo_kernel(E, C, AW, LA, V, DELTA, BP, n, B, K, s2, sb, KB: tl.constexpr):
        """hap_homo_viterbi's row step. E/LA [B,n,K], C/AW/V [B,n], DELTA [B,K] in/out, BP [n,B,K]."""
        b = tl.program_id(0)
        k = tl.arange(0, KB)
        ok = k < K
        ninf = float("-inf")
        d = tl.load(DELTA + b * K + k, mask=ok, other=ninf)
        for t in range(n):
            ro = b * n + t
            ct = tl.load(C + ro)
            awt = tl.load(AW + ro)
            vt = tl.load(V + ro) != 0
            la = tl.load(LA + ro * K + k, mask=ok, other=0.0)
            e = tl.load(E + ro * K + k, mask=ok, other=ninf)
            tp2 = awt * (la + la)
            nct = -ct
            tr_stay = nct * 0.0 + sb
            tr_sw = (nct * s2 + sb * 0.0) + tp2
            m1 = tl.max(d, axis=0)
            i1 = tl.argmax(d, axis=0, tie_break_left=True)
            d2 = tl.where(k == i1, ninf, d)
            m2 = tl.max(d2, axis=0)
            i2 = tl.argmax(d2, axis=0, tie_break_left=True)
            ex = i1 == k
            mg = tl.where(ex, m2, m1)
            ig = tl.where(ex, i2, i1)
            best = d + (tr_stay + 0.0 * tp2)
            src = k
            c1 = mg + tr_sw
            src = tl.where(c1 > best, ig, tl.where(c1 == best, tl.minimum(src, ig), src))
            best = tl.maximum(best, c1)
            d = tl.where(vt, tl.where(ok, e + best, ninf), d)
            src = tl.where(vt, src, k)
            tl.store(BP + (t * B + b).to(tl.int64) * K + k, src.to(BP.dtype.element_ty), mask=ok)
        tl.store(DELTA + b * K + k, d, mask=ok)

    @triton.jit
    def _slice_kernel(E, C, AW, LA, A, A2, V, DELTA, BP, n, B, K, s1, s2, sb, KB: tl.constexpr):
        """hap_slice_viterbi's row step. E/LA [B,n,K], C/AW/V/A/A2 [B,n], DELTA [B,K] in/out, BP [n,B,K]."""
        b = tl.program_id(0)
        k = tl.arange(0, KB)
        ok = k < K
        ninf = float("-inf")
        d = tl.load(DELTA + b * K + k, mask=ok, other=ninf)
        for t in range(n):
            ro = b * n + t
            ct = tl.load(C + ro)
            awt = tl.load(AW + ro)
            vt = tl.load(V + ro) != 0
            fa = tl.load(A + ro)
            fa2 = tl.load(A2 + ro)
            la = tl.load(LA + ro * K + k, mask=ok, other=0.0)
            la_a2 = tl.load(LA + ro * K + fa2)
            e = tl.load(E + ro * K + k, mask=ok, other=ninf)
            nct = -ct
            sb0 = sb * 0.0
            tr_stay = (nct * 0.0 + sb) + awt * 0.0
            base1 = nct * s1 + sb0
            tr1 = base1 + awt * (la + 0.0)
            tr1a = base1 + awt * (la_a2 + 0.0)
            tr2 = (nct * s2 + sb0) + awt * (la_a2 + la)
            m1 = tl.max(d, axis=0)
            i1 = tl.argmax(d, axis=0, tie_break_left=True)
            d2 = tl.where(k == i1, ninf, d)
            m2 = tl.max(d2, axis=0)
            i2 = tl.argmax(d2, axis=0, tie_break_left=True)
            d3 = tl.where(k == i2, ninf, d2)
            m3 = tl.max(d3, axis=0)
            i3 = tl.argmax(d3, axis=0, tie_break_left=True)
            e1 = i1 == k
            mx_k = tl.where(e1, m2, m1)
            ix_k = tl.where(e1, i2, i1)
            e1a = i1 == fa2
            mx_a = tl.where(e1a, m2, m1)
            ix_a = tl.where(e1a, i2, i1)
            x1 = (i1 == fa2) | (i1 == k)
            x2 = (i2 == fa2) | (i2 == k)
            mx_ak = tl.where(~x1, m1, tl.where(~x2, m2, m3))
            ix_ak = tl.where(~x1, i1, tl.where(~x2, i2, i3))
            d_a2 = tl.max(tl.where(k == fa2, d, ninf), axis=0)
            # fixed track stays
            v_same = d + tr_stay
            s_same = k
            c = mx_k + tr1
            s_same = tl.where(c > v_same, ix_k, tl.where(c == v_same, tl.minimum(s_same, ix_k), s_same))
            v_same = tl.maximum(v_same, c)
            # fixed track changes a -> a2: column k == a
            v_ka = d_a2 + tr_stay
            s_ka = fa2
            c = mx_a + tr1a
            s_ka = tl.where(c > v_ka, ix_a, tl.where(c == v_ka, tl.minimum(s_ka, ix_a), s_ka))
            v_ka = tl.maximum(v_ka, c)
            # other columns
            v_ko = d_a2 + tr1
            s_ko = k * 0 + fa2
            c4 = tl.where(k == fa2, ninf, d + tr1a)
            s_ko = tl.where(c4 > v_ko, k, tl.where(c4 == v_ko, tl.minimum(s_ko, k), s_ko))
            v_ko = tl.maximum(v_ko, c4)
            c = mx_ak + tr2
            s_ko = tl.where(c > v_ko, ix_ak, tl.where(c == v_ko, tl.minimum(s_ko, ix_ak), s_ko))
            v_ko = tl.maximum(v_ko, c)
            v_diff = tl.where(k == fa, v_ka, v_ko)
            s_diff = tl.where(k == fa, s_ka, s_ko)
            same = fa == fa2
            best = tl.where(same, v_same, v_diff)
            src = tl.where(same, s_same, s_diff)
            d = tl.where(vt, tl.where(ok, e + best, ninf), d)
            src = tl.where(vt, src, k)
            tl.store(BP + (t * B + b).to(tl.int64) * K + k, src.to(BP.dtype.element_ty), mask=ok)
        tl.store(DELTA + b * K + k, d, mask=ok)

    @triton.jit
    def _backtrace_kernel(BP, LAST, OUT, T1, B, S):
        """OUT [B, T1+1] path from BP [T1, B, S] and LAST [B] (one program per sequence, sequential rows)."""
        b = tl.program_id(0)
        cur = tl.load(LAST + b).to(tl.int64)
        tl.store(OUT + b.to(tl.int64) * (T1 + 1) + T1, cur)
        for i in range(T1):
            t = T1 - 1 - i
            cur = tl.load(BP + (t.to(tl.int64) * B + b) * S + cur).to(tl.int64)
            tl.store(OUT + b.to(tl.int64) * (T1 + 1) + t, cur)


def backtrace(bp, last):
    """[B,T] long Viterbi path from GPU backpointers bp [T-1,B,S] and last-row states last [B] (= _np_backtrace)."""
    T1, B, S = bp.shape
    out = torch.empty(B, T1 + 1, dtype=torch.long, device=bp.device)
    _backtrace_kernel[(B,)](bp.contiguous(), last.to(bp.device).long().contiguous(), out, T1, B, S, num_warps=1)
    return out


def _warps(KB):
    """Warps per program of the [KB,KB] factor recursion (measured on an H200: K=26 2.5, K=62 9, K=89 49 us/row)."""
    return 4 if KB <= 16 else 8 if KB <= 32 else 16 if KB <= 64 else 32


def _chunk_rows(B, S, T):
    return int(max(64, min(8192, ROW_BYTES // max(1, 4 * B * S), T)))


def scan(kind, delta, rows, T, S, bp_dtype, bp_device, scalars, emit=None):
    """The fused equivalent of _viterbi_scan(step, delta, rows, T, S, ...) for one of the three row steps
    (kind = "factor" / "homo" / "slice"). rows: the [B,T,...] row tensors the torch step reads (c, la, aw, v, and
    e / a / a2; for "factor" the per-row emission comes from emit(t0, t1) -> [B,t1-t0,P]). scalars: s1, s2, sb
    (python floats, the values the torch step uses). Returns (final delta, bp [T-1,B,S]) with bp on bp_device
    (None = delta's device). Row 0 is not scanned (as _viterbi_scan)."""
    B = delta.shape[0]
    dev = delta.device
    K = rows["la"].shape[-1]
    off = bp_device is not None and torch.device(bp_device).type != dev.type
    bp = torch.empty(max(T - 1, 0), B, S, dtype=bp_dtype, device=bp_device if off else dev)
    d = delta.float().contiguous().clone()
    KB = max(16, triton.next_power_of_2(K))
    s1, s2, sb = (float(x) for x in scalars)
    n_max = _chunk_rows(B, S if kind == "factor" else 4 * K, T)
    buf = torch.empty(n_max, B, S, dtype=bp_dtype, device=dev) if off else None
    f32 = lambda x: x.float().contiguous()
    for t0 in range(1, T, n_max):
        t1 = min(T, t0 + n_max)
        n = t1 - t0
        c = f32(rows["c"][:, t0:t1]); aw = f32(rows["aw"][:, t0:t1]); la = f32(rows["la"][:, t0:t1])
        v = rows["v"][:, t0:t1].to(torch.int8).contiguous()
        out = buf[:n] if off else bp[t0 - 1:t1 - 1]
        if kind == "factor":
            e = f32(emit(t0, t1))
            _factor_kernel[(B,)](e, c, aw, la, v, d, out, n, B, K, S, s1, s2, sb, KB=KB,
                                 num_warps=_warps(KB), enable_fp_fusion=False)
        elif kind == "homo":
            e = f32(rows["e"][:, t0:t1])
            _homo_kernel[(B,)](e, c, aw, la, v, d, out, n, B, K, s2, sb, KB=KB, num_warps=max(1, _warps(KB) // 8),
                               enable_fp_fusion=False)
        else:
            e = f32(rows["e"][:, t0:t1])
            a = rows["a"][:, t0:t1].to(torch.int32).contiguous(); a2 = rows["a2"][:, t0:t1].to(torch.int32).contiguous()
            _slice_kernel[(B,)](e, c, aw, la, a, a2, v, d, out, n, B, K, s1, s2, sb, KB=KB,
                                num_warps=max(1, _warps(KB) // 8), enable_fp_fusion=False)
        if off:
            bp[t0 - 1:t1 - 1].copy_(out)
    return d, bp
