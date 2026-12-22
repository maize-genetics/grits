"""Pair-free per-haplotype decode (hap_decode): slice emissions equal the pair lattice's, the slice and
homozygous Viterbis equal the masked pair Viterbi, the alternating decode never lowers the pair score (these are
lattice primitives tested on window batches), and inference -- whole chromosome only, factorised by default --
equals the full pair lattice and runs without pair tables. The per-window pair-free inference modes were
removed (CLAUDE.md, "Decoding invariant: whole chromosome only") and must raise."""
import os
import unittest
from unittest import mock

import numpy as np
import torch

import python.crf.train_diploid_indel as tdi
from python.crf.train_diploid_indel import (GRITSCRFDiploidIndel, hap_decode_batch, hap_factor_pair_viterbi,
                                            hap_homo_viterbi, hap_pair_score, hap_shortlist,
                                            hap_shortlist_pair_viterbi, hap_slice_viterbi,
                                            infer_real_founder_pairs, pf_slice_emission)
from python.crf.train_diploid_indel import _peel_redecode_window as peel_redecode

WORK = os.environ.get("GRITS_WORKDIR", "/nonexistent-GRITS_WORKDIR-unset")
CKPT = f"{WORK}/indel_baseline/checkpoints/v6cfullfe-stage2B/last.ckpt"
ROWS = f"{WORK}/scratch/editmatch/model_eval_E/rows_0.1"


def _model(K=5, extra=False, pair_tables=True, seed=0):
    torch.manual_seed(seed)
    m = GRITSCRFDiploidIndel(num_parents=K, d_model=16, n_heads=2, n_layers=1, emission="likelihood_dist",
                             pair_emission="mixture", time_local_emis=True, founder_affinity=True,
                             tie_aware_loss=True, supervised_heads="stage2", extra_heads=extra,
                             pair_tables=pair_tables)
    with torch.no_grad():                       # non-trivial CRF scalars so every term matters
        m.aff_w.fill_(1.7)
        m.het_w.fill_(0.8)
        if extra:
            m.dos_w.fill_(0.6)
    return m.eval()


def _data(K=5, N=4, T=24, step=2000, seed=1):
    rng = np.random.default_rng(seed)
    tern = rng.choice([-1, 0, 1], (N, T, K), p=[0.2, 0.4, 0.4]).astype(np.float32)
    dist = rng.integers(-1, 90, (N, T, K)).astype(np.float32)
    count = rng.integers(0, 5, (N, T, K)).astype(np.float32)
    data = np.concatenate([tern, np.zeros((N, T, 2), np.float32), dist, count], -1)
    pos = np.arange(N * T, dtype=np.int64) * step
    contig = (np.arange(N * T) >= N * T // 2).astype(np.int64)
    return data, (pos + (contig << 40)).reshape(N, T)


def _route(hybrid, in_panel=False):
    real = tdi.route_real_sample

    def f(M, row_bin, informative_max=12):
        r = real(M, row_bin, informative_max)
        r["hybrid"], r["in_panel"] = hybrid, in_panel
        return r
    return mock.patch.object(tdi, "route_real_sample", f)


@torch.no_grad()
def _forward_both(m, data, K, rho=0.1):
    """(emis_p, c, pair-free model state) for the same windows: pair forward then pair-free forward."""
    tern = torch.tensor(data[..., :K])
    dist = torch.tensor(data[..., K + 2:2 * K + 2])
    x = torch.stack([tern, dist], -1)
    count = torch.tensor(data[..., 2 * K + 2:])
    ext = torch.rand(x.shape[0], K, 2, generator=torch.Generator().manual_seed(3))
    aff = torch.rand(K, generator=torch.Generator().manual_seed(4)).expand(x.shape[0], -1)
    m.del_rho, m.del_win = rho, 0
    m._pairfree = False
    emis_p, _g, c = m(x, ext_emb=ext, count=count, aff_pred=aff)
    m._pairfree = True
    none, _g2, c2 = m(x, ext_emb=ext, count=count, aff_pred=aff)
    m._pairfree = False
    assert none is None and torch.equal(c, c2)
    return emis_p, c, tern


def _random_track(B, T, K, seed, p=0.2):
    g = torch.Generator().manual_seed(seed)
    f = torch.randint(0, K, (B, 1), generator=g).expand(B, T).clone()
    for t in range(1, T):
        sw = torch.rand(B, generator=g) < p
        f[:, t] = torch.where(sw, torch.randint(0, K, (B,), generator=g), f[:, t - 1])
    return f


class TestSliceEmission(unittest.TestCase):
    def _check(self, extra, rho, knock=None):
        K = 5
        m = _model(K, extra=extra)
        data, _ = _data(K)
        m._knock = knock or {}
        emis_p, c, _ = _forward_both(m, data, K, rho)
        B, T, _ = emis_p.shape
        K1 = K + 1
        f = _random_track(B, T, K1, 7)
        e = pf_slice_emission(m, f)
        idx = m.pair_table[f.unsqueeze(-1).expand(B, T, K1), torch.arange(K1).view(1, 1, K1).expand(B, T, K1)]
        np.testing.assert_array_equal(e.numpy(), emis_p.gather(2, idx).numpy())
        d = pf_slice_emission(m, None)
        hidx = m.pair_table[torch.arange(K1), torch.arange(K1)]
        np.testing.assert_array_equal(d.numpy(), emis_p[..., hidx].numpy())
        m._knock = {}

    def test_presence(self):
        self._check(False, 0.1)

    def test_plain_mixture(self):
        self._check(False, None)

    def test_extra_heads_dosage_and_nonull(self):
        self._check(True, 0.1, {"nonull": True})


class TestSliceViterbi(unittest.TestCase):
    """hap_slice_viterbi == peel_redecode's masked pair Viterbi (same path, bit for bit) for random fixed tracks,
    tempering weights and hap_switch scales."""

    def test_matches_masked_pair_viterbi(self):
        K = 5
        for extra, seed, (one, two), (beta, gamma) in [(False, 0, (1.0, 1.0), (1.0, 1.0)),
                                                       (True, 1, (0.6, 0.6), (0.75, 2.0)),
                                                       (False, 2, (1.5, 1.5), (0.5, 1.5)),
                                                       (False, 3, (0.7, 1.3), (1.0, 1.0))]:
            m = _model(K, extra=extra, seed=seed)
            data, _ = _data(K, N=6, T=40, seed=seed + 10)
            emis_p, c, tern = _forward_both(m, data, K)
            m._pairfree = True
            _forward_both(m, data, K)                      # leaves _pf set by the pair-free pass
            B, T, _ = emis_p.shape
            f = _random_track(B, T, K + 1, seed + 20, p=0.15)
            m._nsw_dec = tdi.hap_switch_nsw(m.nsw_pair, one, two)
            m._hs_scalars = (one, two)
            match = torch.cat([tern.round() == 1, torch.zeros(B, T, 1, dtype=torch.bool)], -1)
            path, free_ref = peel_redecode(m, emis_p, c, match, f, beta, gamma)
            mf = match.gather(2, f.unsqueeze(-1)).squeeze(-1)
            w = torch.where(mf, torch.tensor(beta), torch.tensor(gamma))
            free = hap_slice_viterbi(m, pf_slice_emission(m, f).float() * w.unsqueeze(-1), c, f)
            lo, hi = torch.minimum(f, free), torch.maximum(f, free)
            self.assertTrue(torch.equal(m.pair_table[lo, hi], path), (extra, seed))
            m._nsw_dec = None
            m._hs_scalars = None

    def test_phase_swap_is_free(self):
        """Fixed track jumps a -> b while the true pair stays {a, b}: the free track must follow b -> a at no
        switch cost (pair transition with nsw 0), not keep b and pay a double-founder pair."""
        K = 3
        m = _model(K)
        data, _ = _data(K, N=1, T=20)
        _forward_both(m, data, K)
        _forward_both(m, data, K)
        T, K1 = 20, K + 1
        m._pf = dict(ll=torch.zeros(1, T, K1), lw=None, log_g=torch.zeros(1, T, 1) - 1e-6,
                     log_1mg=torch.full((1, T, 1), -14.0), lq=None, la=torch.full((1, K1), -1.0),
                     aw=torch.ones(1), dos=None, nonull=False, homo=False, Kf=K)
        E = torch.full((1, T, K1), -5.0)
        f = torch.zeros(1, T, dtype=torch.long)
        f[:, 10:] = 1
        E[0, :10, 1] = 0.0                                  # {0,1} best before
        E[0, 10:, 0] = 0.0                                  # {1,0} best after
        c = torch.full((1, T), 2.0)
        free = hap_slice_viterbi(m, E, c, f)
        self.assertEqual(free[0, :10].tolist(), [1] * 10)
        self.assertEqual(free[0, 10:].tolist(), [0] * 10)
        lo, hi = torch.minimum(f, free), torch.maximum(f, free)
        sc = hap_pair_score(m, lo, hi, c)
        self.assertAlmostEqual(float(sc), 0.0 * T + 2 * -1.0, places=4)    # init prior only, no switch paid


class TestHomoViterbi(unittest.TestCase):
    def test_matches_pair_homoroute(self):
        K = 5
        for extra, seed, hs in [(False, 0, None), (True, 1, (0.6, 0.6)), (False, 2, (1.5, 1.5))]:
            m = _model(K, extra=extra, seed=seed)
            data, _ = _data(K, N=6, T=40, seed=seed + 30)
            m._knock = {"homo": True}
            emis_p, c, _ = _forward_both(m, data, K)
            if hs:
                m._nsw_dec = tdi.hap_switch_nsw(m.nsw_pair, *hs)
                m._hs_scalars = hs
            ref = m.crf_decode(emis_p, c)
            m._pairfree = True
            _forward_both(m, data, K)
            h = hap_homo_viterbi(m, pf_slice_emission(m, None), c)
            self.assertTrue(torch.equal(m.pair_table[h, h], ref))
            m._knock, m._nsw_dec, m._hs_scalars = {}, None, None


class TestAlternatingDecode(unittest.TestCase):
    def test_score_never_below_homozygous_and_matches_pair_score(self):
        K = 5
        m = _model(K)
        data, _ = _data(K, N=8, T=48, seed=5)
        emis_p, c, tern = _forward_both(m, data, K)
        pair = m.crf_decode(emis_p, c)
        # hap_pair_score reproduces the pair CRF score of the pair Viterbi path
        lo_p, hi_p = m.pi[pair], m.pj[pair]
        ref = emis_p.gather(2, pair.unsqueeze(-1)).squeeze(-1).sum(1) + m._init_prior.gather(1, pair[:, :1]).squeeze(1)
        for t in range(1, pair.shape[1]):
            tr = tdi._prior_trans(c[:, t], m.nsw_pair, m.stay_bonus, m._trans_prior)
            ref = ref + tr[torch.arange(pair.shape[0]), pair[:, t - 1], pair[:, t]]
        _forward_both(m, data, K)
        m._pf = None
        m._pairfree = True
        tern_t = torch.tensor(data[..., :K]); dist = torch.tensor(data[..., K + 2:2 * K + 2])
        ext = torch.rand(tern_t.shape[0], K, 2, generator=torch.Generator().manual_seed(3))
        aff = torch.rand(K, generator=torch.Generator().manual_seed(4)).expand(tern_t.shape[0], -1)
        with torch.no_grad():
            m(torch.stack([tern_t, dist], -1), ext_emb=ext, count=torch.tensor(data[..., 2 * K + 2:]), aff_pred=aff)
        np.testing.assert_allclose(hap_pair_score(m, lo_p, hi_p, c).numpy(), ref.numpy(), rtol=1e-5, atol=1e-3)
        h = hap_homo_viterbi(m, pf_slice_emission(m, None), c)
        s_h = hap_pair_score(m, h, h, c)
        lo, hi = hap_decode_batch(m, c, tern, hybrid=True, iters=6)
        s = hap_pair_score(m, lo, hi, c)
        s_pair = hap_pair_score(m, lo_p, hi_p, c)
        self.assertTrue(torch.all(s >= s_h - 1e-3))
        self.assertTrue(torch.all(s <= s_pair + 1e-3))     # the pair Viterbi is the global optimum
        m._pairfree = False

    def test_finds_hybrid_pair(self):
        """Two founders each explain alternate rows: the homozygous init picks one, the slice re-decode adds the
        other, matching the pair Viterbi."""
        K = 4
        m = _model(K)
        T, K1 = 60, K + 1
        ll = torch.full((1, T, K1), -3.0)
        ll[0, 0::2, 1] = 0.0
        ll[0, 1::2, 3] = 0.0
        m._pf = dict(ll=ll, lw=None, log_g=torch.full((1, T, 1), -0.01), log_1mg=torch.full((1, T, 1), -4.6),
                     lq=None, la=torch.full((1, K1), -1.6), aw=torch.ones(1), dos=None, nonull=False, homo=False,
                     Kf=K)
        c = torch.full((1, T), 4.0)
        lo, hi = hap_decode_batch(m, c, torch.zeros(1, T, K), hybrid=True)
        self.assertEqual(set(zip(lo[0].tolist(), hi[0].tolist())), {(1, 3)})


class TestFactorisedPairViterbi(unittest.TestCase):
    """hap_factor_pair_viterbi (O(K^2) per row, no [P,P] tensors) == the pair Viterbi, bit for bit."""

    def test_matches_pair_viterbi(self):
        K = 6
        for extra, seed, hs in [(False, 0, None), (True, 1, (0.6, 0.6)), (False, 2, (1.5, 1.5))]:
            m = _model(K, extra=extra, seed=seed)
            with torch.no_grad():
                m.log_xo_scale.fill_(-3.0)               # switch costs > 0, as in the trained model
            data, _ = _data(K, N=6, T=40, seed=seed + 40)
            emis_p, c, _ = _forward_both(m, data, K)
            self.assertGreater(float(c[:, 1:].min()), 0.0)
            if hs:
                m._nsw_dec = tdi.hap_switch_nsw(m.nsw_pair, *hs)
                m._hs_scalars = hs
            ref = m.crf_decode(emis_p, c)
            m._pairfree = True
            _forward_both(m, data, K)
            lo, hi = hap_factor_pair_viterbi(m, c)
            self.assertTrue(torch.equal(m.pair_table[lo, hi], ref), (extra, seed))
            # shortlist with every founder = the exact pair Viterbi too
            cand = torch.arange(K + 1).expand(c.shape[0], -1)
            l2, h2 = hap_shortlist_pair_viterbi(m, c, cand)
            self.assertTrue(torch.equal(m.pair_table[l2, h2], ref))
            m._nsw_dec, m._hs_scalars = None, None

    def test_shortlist_never_below_alt(self):
        K = 6
        m = _model(K)
        data, _ = _data(K, N=8, T=48, seed=9)
        _emis, c, tern = _forward_both(m, data, K)
        m._pairfree = True
        _forward_both(m, data, K)
        lo, hi = hap_decode_batch(m, c, tern, mode="alt")
        l2, h2 = hap_decode_batch(m, c, tern, mode="shortlist", shortlist=4)
        self.assertTrue(torch.all(hap_pair_score(m, l2, h2, c) >= hap_pair_score(m, lo, hi, c) - 1e-3))
        cand = hap_shortlist(m, [lo, hi], tern, 4)
        self.assertEqual(cand.shape, (c.shape[0], 4))
        self.assertTrue(all(len(set(r)) == 4 for r in cand.tolist()))


class TestInference(unittest.TestCase):
    def test_non_hybrid_identical_and_no_pair_tables(self):
        K = 5
        m = _model(K)
        data, rb = _data(K, N=6, T=32)
        kw = dict(device="cpu", route=True, row_bin=rb, knockout="homoroute", preset="placedfix_hetdel_hs_peel")
        with _route(False):
            ref = infer_real_founder_pairs(m, data, K, hap_decode="lattice", **kw)
            hap = infer_real_founder_pairs(m, data, K, **kw)
        for x, y in zip(ref, hap):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(m._pairfree)
        # same weights, no pair tables: hybrid and non-hybrid decodes identical to the tabled model's hap_decode
        m2 = _model(K, pair_tables=False)
        m2.load_state_dict({k: v for k, v in m.state_dict().items()
                            if k not in ("pi", "pj", "pair_table", "nsw_pair", "homo_mask", "newf1", "newf2")})
        self.assertFalse(hasattr(m2, "nsw_pair"))
        for hyb in (False, True):
            with _route(hyb):
                a = infer_real_founder_pairs(m, data, K, **kw)
                b = infer_real_founder_pairs(m2, data, K, **kw)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_default_unchanged_by_timings(self):
        K = 5
        m = _model(K)
        data, rb = _data(K)
        kw = dict(device="cpu", route=True, row_bin=rb, preset="placedfix_hetdel_hs_peel", knockout="homoroute")
        with _route(True):
            a = infer_real_founder_pairs(m, data, K, **kw)
            tm = {}
            b = infer_real_founder_pairs(m, data, K, timings=tm, **kw)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertIn("decode_s", tm)
        self.assertIn("forward_s", tm)

    def test_per_window_pair_free_modes_removed(self):
        K = 5
        m = _model(K)
        data, rb = _data(K)
        kw = dict(device="cpu", route=True, row_bin=rb, knockout="homoroute")
        for hd in (dict(iters=4), dict(mode="alt", iters=4), dict(mode="shortlist", shortlist=4)):
            with self.assertRaises(tdi.PerWindowDecodeRemovedError):
                infer_real_founder_pairs(m, data, K, preset="placedfix_hetdel_hs_peel", hap_decode=hd, **kw)
        for pr in ("placedfix_hetdel_hs_peel_haptrack", "placedfix_hetdel_hs_peel_hapshort16"):
            with self.assertRaises(tdi.PerWindowDecodeRemovedError):
                infer_real_founder_pairs(m, data, K, preset=pr, **kw)


@unittest.skipUnless(os.path.exists(CKPT) and os.path.isdir(ROWS), "emE checkpoint / rows not available")
class TestHapDecodeRealRow(unittest.TestCase):
    """emE checkpoint, first 16 windows of real 0.1x rows, promoted preset, whole-chromosome decode: the default
    factorised decode is bit-identical to the full pair lattice on an inbred and a hybrid row."""

    @classmethod
    def setUpClass(cls):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/simval-corpus/scripts"))
        import heldout_assembly_eval as hae
        cls.m = GRITSCRFDiploidIndel.load_from_checkpoint(CKPT, map_location="cpu", strict=False).eval()
        cls.rows = {}
        for name in ("eval__OUT-HYB__Tx303xA188__0.1x", "eval__OUT-INBRED__Tx303__0.1x"):
            d = f"{ROWS}/{name}"
            data = np.load(f"{d}/windowed_k25native_wcount.npy", mmap_mode="r")
            layout = hae.load_contig_layout(f"{d}/raw.npy.bins.tsv", data.shape[1], bin_size=256)
            rb = np.concatenate([np.asarray(pos, np.int64) + (ci << 40) for ci, (_c, pos, _n) in enumerate(layout)]
                                ).reshape(data.shape[0], data.shape[1])
            cls.rows[name] = (np.ascontiguousarray(data[:16]), rb[:16])

    def _run(self, name, **kw):
        data, rb = self.rows[name]
        return infer_real_founder_pairs(self.m, data, 25, device="cpu", preset="placedfix_hetdel_hs_peel",
                                        route=True, row_bin=rb, knockout="homoroute", **kw)

    def test_inbred_identical(self):
        a = self._run("eval__OUT-INBRED__Tx303__0.1x", hap_decode="lattice")
        b = self._run("eval__OUT-INBRED__Tx303__0.1x")
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_hybrid_factor_identical(self):
        a = self._run("eval__OUT-HYB__Tx303xA188__0.1x", hap_decode="lattice")
        b = self._run("eval__OUT-HYB__Tx303xA188__0.1x")
        c = self._run("eval__OUT-HYB__Tx303xA188__0.1x", hap_decode=dict(mode="factor"))
        for x, y, z in zip(a, b, c):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(x, z)


if __name__ == "__main__":
    unittest.main()
