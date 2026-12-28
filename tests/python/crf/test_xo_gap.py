import unittest

import numpy as np
import torch

from python.crf.train_diploid_indel import (GRITSCRFDiploidIndel, gap_scaled_cost, infer_real_founder_pairs,
                                            row_gaps_bp)


def _model_data(K=4, N=3, T=16, seed=1):
    torch.manual_seed(0)
    m = GRITSCRFDiploidIndel(num_parents=K, d_model=16, n_heads=2, n_layers=1, emission="likelihood_dist",
                             pair_emission="mixture", time_local_emis=True, founder_affinity=True,
                             tie_aware_loss=True, supervised_heads="stage2").eval()
    rng = np.random.default_rng(seed)
    tern = rng.integers(-1, 2, (N, T, K)).astype(np.float32)
    dist = rng.integers(-1, 90, (N, T, K)).astype(np.float32)
    cnt = rng.integers(0, 5, (N, T, K)).astype(np.float32)
    data = np.concatenate([tern, np.zeros((N, T, 2), np.float32), dist, cnt], -1)
    return m, data


class TestXoGap(unittest.TestCase):
    def test_cost_identity_and_monotone(self):
        p = torch.tensor([[1e-6, 1e-3, 0.05, 0.3]])
        off = torch.tensor(0.6931)
        c = -torch.log(p) + torch.log1p(-p) + off
        torch.testing.assert_close(gap_scaled_cost(c, off, torch.ones_like(c)), c, rtol=1e-5, atol=1e-4)
        c2 = gap_scaled_cost(c, off, torch.full_like(c, 2.0))
        c05 = gap_scaled_cost(c, off, torch.full_like(c, 0.5))
        self.assertTrue(bool((c2 < c).all()) and bool((c05 > c).all()))
        # small p: probability scales ~linearly with the gap
        pn = torch.sigmoid(off - gap_scaled_cost(c, off, torch.full_like(c, 3.0)))
        self.assertAlmostEqual(float(pn[0, 0] / p[0, 0]), 3.0, places=3)

    def test_row_gaps(self):
        rb = np.array([[0, 256, 256, 1024], [5000, 4744, 4744, 0]]) + (3 << 40)
        g = row_gaps_bp(rb, 2, 4)
        np.testing.assert_array_equal(g, [[256, 256, 0, 768], [256, 256, 0, 4744]])

    def test_uniform_gap_equal_to_xo_gap_leaves_calls(self):
        K, N, T = 4, 3, 16
        m, data = _model_data(K, N, T)
        rb = (np.arange(N * T, dtype=np.int64) * 2000).reshape(N, T)
        kw = dict(device="cpu", batch_size=2, route=True, row_bin=rb, knockout="homoroute",
                  preset="placedfix_hetdel_hs_peel")
        lo0, hi0 = infer_real_founder_pairs(m, data, K, **kw)
        lo1, hi1 = infer_real_founder_pairs(m, data, K, xo_gap=2000.0, **kw)    # 500 rows/Mb = own density
        np.testing.assert_array_equal(lo0, lo1)
        np.testing.assert_array_equal(hi0, hi1)
        lo2, hi2 = infer_real_founder_pairs(m, data, K, decode="wholechrom", xo_gap=2000.0,
                                            **{k: v for k, v in kw.items() if k != "preset"})
        lo3, hi3 = infer_real_founder_pairs(m, data, K, decode="wholechrom",
                                            **{k: v for k, v in kw.items() if k != "preset"})
        np.testing.assert_array_equal(lo2, lo3)
        np.testing.assert_array_equal(hi2, hi3)

    def test_huge_gap_cheaper_switching(self):
        K, N, T = 4, 3, 16
        m, data = _model_data(K, N, T)
        rb = (np.arange(N * T, dtype=np.int64) * 2000).reshape(N, T)
        kw = dict(device="cpu", batch_size=2, route=False, row_bin=rb, hap_decode="lattice")
        lo0, hi0 = infer_real_founder_pairs(m, data, K, **kw)
        # every gap 1e6 x the scale: switch costs go negative, which the factorised decode cannot take (it raises,
        # see test_wholechrom_review.py); the full whole-chromosome lattice is exact for any costs
        lo1, hi1 = infer_real_founder_pairs(m, data, K, xo_gap=2e-3, **kw)
        n = lambda lo, hi: int(((lo[:, 1:] != lo[:, :-1]) | (hi[:, 1:] != hi[:, :-1])).sum())
        self.assertGreaterEqual(n(lo1, hi1), n(lo0, hi0))


if __name__ == "__main__":
    unittest.main()
