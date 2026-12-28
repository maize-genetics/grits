"""Factorised pair decode (the default; hap_decode mode "factor") on the whole-chromosome lattice -- the only
decode mode -- equals the full pair lattice (hap_decode="lattice"), with and without the peel passes, with one or
several windows per contig; brute force on a tiny lattice."""
import itertools
import unittest
import unittest.mock

import numpy as np
import torch

import python.crf.train_diploid_indel as tdi
from python.crf.train_diploid_indel import hap_factor_pair_viterbi, hap_pair_score, infer_real_founder_pairs
from tests.python.crf.test_hap_decode import _data, _forward_both, _model, _route

PEEL = dict(beta=0.5, gamma=1.5, iters=2)


def _m(K, seed=0, extra=False):
    m = _model(K, extra=extra, seed=seed)
    with torch.no_grad():
        m.log_xo_scale.fill_(-3.0)               # switch costs > 0, as in the trained models
    return m


def _run(m, data, rb, K, **kw):
    return infer_real_founder_pairs(m, data, K, device="cpu", route=True, row_bin=rb, knockout="homoroute",
                                    preset="placedfix_hetdel_hs", **kw)


class TestFactorEqualsPairLattice(unittest.TestCase):
    def _check(self, N, peel, hybrid, extra=False, own=False):
        K = 5
        for seed in (0, 1):
            m = _m(K, seed, extra)
            data, rb = _data(K, N=N, T=24, seed=seed + 7)            # 2 contigs x N/2 windows
            kw = {}
            if peel:
                kw["peel"] = PEEL
            if own:
                o = np.ones(data.shape[:2], bool)
                o[2, :8] = False; o[5, :8] = False                    # last window of each contig overlaps
                kw["own"] = o
            with _route(hybrid):
                ref = _run(m, data, rb, K, hap_decode="lattice", **kw)
                fac = _run(m, data, rb, K, **kw)
                fac2 = _run(m, data, rb, K, hap_decode=dict(mode="factor"), **kw)
            msk = kw["own"] if own else np.ones(data.shape[:2], bool)
            for x, y, z in zip(ref, fac, fac2):
                np.testing.assert_array_equal(x[msk], y[msk], err_msg=f"N={N} peel={peel} hyb={hybrid} s={seed}")
                np.testing.assert_array_equal(y, z)

    def test_one_window_per_contig(self):
        for peel in (False, True):
            for hyb in (False, True):
                self._check(2, peel, hyb)
        self._check(2, True, True, extra=True)

    def test_wholechrom(self):
        for peel in (False, True):
            for hyb in (False, True):
                self._check(6, peel, hyb)
        self._check(6, True, True, extra=True)
        self._check(6, True, True, own=True)

    def test_backtrace_both_paths(self):
        """_backtrace: the torch row loop (short sequences, any device) and the compiled CPU loop (long) agree."""
        g = torch.Generator().manual_seed(7)
        bp = torch.randint(0, 9, (50, 3, 9), generator=g).to(torch.int16)
        last = torch.randint(0, 9, (3,), generator=g)
        a = tdi._backtrace(bp, last, "cpu")
        with unittest.mock.patch.object(tdi, "LONG_ROWS", 0):
            b = tdi._backtrace(bp, last, "cpu")
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(a.shape, (3, 51))

    def test_compiled_cpu_row_loops_same_calls(self):
        """Whole chromosomes longer than LONG_ROWS run the backtrace and the peel phasing as compiled CPU loops
        (_np_backtrace / _np_phase); forcing them on short inputs changes no call (factorised and lattice)."""
        K = 5
        m = _m(K, 3)
        data, rb = _data(K, N=6, T=24, seed=41)
        g = torch.Generator().manual_seed(5)
        lo, hi = torch.randint(0, 6, (3, 300), generator=g), torch.randint(0, 6, (3, 300), generator=g)
        ref_phase = tdi.phase_pair_path(lo, hi)
        with _route(True):
            ref = [_run(m, data, rb, K, peel=PEEL), _run(m, data, rb, K, peel=PEEL, hap_decode="lattice")]
            with unittest.mock.patch.object(tdi, "LONG_ROWS", 0):
                got = [_run(m, data, rb, K, peel=PEEL), _run(m, data, rb, K, peel=PEEL, hap_decode="lattice")]
                ph = tdi.phase_pair_path(lo, hi)
        for r, g_ in zip(ref, got):
            for x, y in zip(r, g_):
                np.testing.assert_array_equal(x, y)
        for x, y in zip(ref_phase, ph):
            self.assertTrue(torch.equal(x, y))

    def test_batches_and_cpu_backpointers_same_calls(self):
        """Splitting the contigs into several decode batches, and keeping a contig's backpointers in CPU memory
        (_wholechrom_batches' fallback for a chromosome too large for the GPU budget), change no call."""
        K = 5
        m = _m(K, 2)
        data, rb = _data(K, N=6, T=24, seed=31)
        with _route(True):
            ref = _run(m, data, rb, K, peel=PEEL)
            for budget in (1.0, 2e4):                  # 1 byte: every contig alone, CPU backpointers
                real = tdi.hap_decode_wholechrom
                with unittest.mock.patch.object(tdi, "hap_decode_wholechrom",
                                                lambda *a, **k: real(*a, **{**k, "budget": budget})):
                    got = _run(m, data, rb, K, peel=PEEL)
                for x, y in zip(ref, got):
                    np.testing.assert_array_equal(x, y)
        # on the CPU the backpointers already live in CPU memory: one sequence per batch, no bp_device move
        self.assertEqual(tdi._wholechrom_batches([10, 30, 20], 5, "cpu", budget=1.0),
                         [([1], None), ([2], None), ([0], None)])

    def test_unsupported(self):
        K = 5
        m = _m(K)
        data, rb = _data(K, N=6, T=24)
        with _route(True):
            with self.assertRaises(tdi.PerWindowDecodeRemovedError):
                _run(m, data, rb, K, decode="wholechrom", hap_decode=dict(mode="alt"))
            with self.assertRaises(tdi.PerWindowDecodeRemovedError):
                _run(m, data, rb, K, posterior={})


class TestFactorBruteForce(unittest.TestCase):
    def test_tiny_lattice(self):
        """Every pair path of a 2-founder (+ null) panel over 5 rows: the factorised path has the best score."""
        K, T = 2, 5
        for seed in range(3):
            m = _m(K, seed)
            data, _ = _data(K, N=2, T=T, seed=seed + 20)
            _e, c, _t = _forward_both(m, data, K)
            m._pairfree = True
            _forward_both(m, data, K)
            lo, hi = hap_factor_pair_viterbi(m, c)
            got = hap_pair_score(m, lo, hi, c)
            pairs = [(i, j) for i in range(K + 1) for j in range(i, K + 1)]
            paths = list(itertools.product(range(len(pairs)), repeat=T))
            best = torch.full((c.shape[0],), -float("inf"))
            for chunk in range(0, len(paths), 4096):
                pp = torch.tensor(paths[chunk:chunk + 4096])                     # [M,T]
                L = torch.tensor([[pairs[q][0] for q in row] for row in pp.tolist()])
                H = torch.tensor([[pairs[q][1] for q in row] for row in pp.tolist()])
                for b in range(c.shape[0]):
                    pf = m._pf
                    sub = {k: (v[b:b + 1].expand(len(pp), *v.shape[1:]) if torch.is_tensor(v) else
                               tuple(x[b:b + 1].expand(len(pp), *x.shape[1:]) for x in v) if isinstance(v, tuple)
                               else v) for k, v in pf.items()}
                    m._pf = sub
                    s = hap_pair_score(m, L, H, c[b:b + 1].expand(len(pp), -1))
                    m._pf = pf
                    best[b] = torch.maximum(best[b], s.max())
            m._pairfree = False
            self.assertTrue(torch.allclose(got, best, atol=1e-4), (seed, got, best))


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph path needs a GPU")
class TestGraphScan(unittest.TestCase):
    def test_graph_equals_eager(self):
        """Whole-chromosome factorised decode with CUDA-graph row loops == the eager loops (one long contig)."""
        K = 5
        m = _m(K, 3).cuda()
        data, rb = _data(K, N=16, T=40, seed=5)
        rb = rb & ((1 << 40) - 1)                                     # one contig of 640 rows (> one graph chunk)
        kw = dict(peel=PEEL)
        out = {}
        for g in (False, True):
            with _route(True), unittest.mock.patch.object(tdi, "_GRAPH_DEFAULT", g):
                out[g] = infer_real_founder_pairs(m, data, K, device="cuda", route=True, row_bin=rb,
                                                  knockout="homoroute", preset="placedfix_hetdel_hs", **kw)
        for x, y in zip(out[False], out[True]):
            np.testing.assert_array_equal(x, y)


class TestWholechromMulti(unittest.TestCase):
    def test_pooled_equals_single(self):
        """Several samples deferred and decoded together == each decoded alone (hybrid and not, peel or not)."""
        K = 5
        m = _m(K, 4)
        for peel in (None, PEEL):
            items, single = [], []
            for seed, hyb in ((11, True), (12, False), (13, True)):
                data, rb = _data(K, N=6, T=24, seed=seed)
                kw = {}
                if peel:
                    kw["peel"] = peel
                with _route(hyb):
                    single.append(_run(m, data, rb, K, **kw))
                    self.assertEqual(_run(m, data, rb, K, wholechrom_defer=items, **kw), (None, None))
            pooled = tdi.hap_decode_wholechrom_multi(m, items, "cpu", bp_bytes=1e4)    # forces several batches
            for (a, b), (x, y) in zip(single, pooled):
                np.testing.assert_array_equal(a, x)
                np.testing.assert_array_equal(b, y)
