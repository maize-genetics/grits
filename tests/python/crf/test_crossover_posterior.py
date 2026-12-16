import itertools
import unittest

import numpy as np
import torch

from python.crf.crf_kernels import build_pair_tables
from python.crf.train_diploid_indel import (GRITSCRFDiploidIndel, _prior_trans, crf_forward_backward_prior,
                                            crf_interval_log_prob, infer_real_founder_pairs)


def _lattice(K=3, T=5, seed=0, seg=False):
    g = torch.Generator().manual_seed(seed)
    pi, pj, _, nsw = build_pair_tables(K)
    P = pi.numel()
    emis = torch.randn(1, T, P, generator=g)
    c = torch.rand(1, T, generator=g) * 2
    tp = torch.randn(1, P, P, generator=g) * 0.3
    ip = torch.randn(1, P, generator=g) * 0.3
    sg = torch.randn(1, T, P, generator=g) * 0.2 if seg else None
    return emis, c, nsw, torch.tensor(0.4), tp, ip, sg


def _brute(emis, c, nsw, sb, tp, ip, sg):
    """log score of every path, by enumeration."""
    T, P = emis.shape[1:]
    out = {}
    for path in itertools.product(range(P), repeat=T):
        s = emis[0, 0, path[0]] + ip[0, path[0]] + (sg[0, 0, path[0]] if sg is not None else 0)
        for t in range(1, T):
            tr = _prior_trans(c[:, t], nsw, sb, tp, None if sg is None else sg[:, t])[0]
            s = s + tr[path[t - 1], path[t]] + emis[0, t, path[t]]
        out[path] = float(s)
    return out


class TestCrossoverPosterior(unittest.TestCase):
    def test_marginals_and_interval_match_enumeration(self):
        for seg in (False, True):
            emis, c, nsw, sb, tp, ip, sg = _lattice(K=2, T=5, seg=seg)
            la, lb, lz = crf_forward_backward_prior(emis, c, nsw, sb, tp, ip, sg)
            sc = _brute(emis, c, nsw, sb, tp, ip, sg)
            v = np.array(list(sc.values()))
            lzb = np.log(np.exp(v - v.max()).sum()) + v.max()
            self.assertAlmostEqual(float(lz[0]), lzb, places=4)
            P = emis.shape[2]
            post = torch.exp(la + lb - lz.view(-1, 1, 1))[0]
            for t in range(5):
                for p in range(P):
                    pb = sum(np.exp(s - lzb) for path, s in sc.items() if path[t] == p)
                    self.assertAlmostEqual(float(post[t, p]), pb, places=4)
            allowed = torch.zeros(2, P, dtype=torch.bool)
            allowed[0, [0, 1]] = True
            allowed[1, [1, 2]] = True
            got = crf_interval_log_prob(emis[0], c[0], nsw, sb, tp[0], la[0], lb[0], lz[0], 1, 3, allowed,
                                        None if sg is None else sg[0]).exp()
            for m in range(2):
                ok = set(np.flatnonzero(allowed[m].numpy()))
                pb = sum(np.exp(s - lzb) for path, s in sc.items() if all(path[t] in ok for t in (1, 2, 3)))
                self.assertAlmostEqual(float(got[m]), pb, places=4)

    def test_posterior_option_leaves_calls_unchanged(self):
        K, N, T = 4, 3, 16
        torch.manual_seed(0)
        m = GRITSCRFDiploidIndel(num_parents=K, d_model=16, n_heads=2, n_layers=1, emission="likelihood_dist",
                                 pair_emission="mixture", time_local_emis=True, founder_affinity=True,
                                 tie_aware_loss=True, supervised_heads="stage2").eval()
        rng = np.random.default_rng(1)
        tern = rng.integers(-1, 2, (N, T, K)).astype(np.float32)
        dist = rng.integers(-1, 90, (N, T, K)).astype(np.float32)
        cnt = rng.integers(0, 5, (N, T, K)).astype(np.float32)
        data = np.concatenate([tern, np.zeros((N, T, 2), np.float32), dist, cnt], -1)
        rb = (np.arange(N * T, dtype=np.int64) * 2000).reshape(N, T)
        kw = dict(device="cpu", batch_size=2, route=True, row_bin=rb, knockout="homoroute",
                  preset="placedfix_hetdel_hs_peel")
        lo0, hi0 = infer_real_founder_pairs(m, data, K, **kw)
        store = {}
        lo1, hi1 = infer_real_founder_pairs(m, data, K, posterior=store, **kw)
        np.testing.assert_array_equal(lo0, lo1)
        np.testing.assert_array_equal(hi0, hi1)
        self.assertEqual(len(store["windows"]), N)
        w = store["windows"][0]
        post = torch.exp(w["log_alpha"] + w["log_beta"] - w["log_z"])
        np.testing.assert_allclose(post.sum(1).numpy(), 1.0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
