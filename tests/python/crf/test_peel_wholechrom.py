import unittest

import numpy as np
import torch

from python.crf.train_diploid_indel import (_viterbi_wholechrom, infer_real_founder_pairs,
                                            peel_decode_wholechrom)
from python.crf.train_diploid_indel import _peel_decode_window as peel_decode
from tests.python.crf.test_peel_decode import TestPeelSynthetic, _data, _model, _route


def _infer(m, data, rb, **kw):
    return infer_real_founder_pairs(m, data, 4, device="cpu", route=True, row_bin=rb, **kw)


class TestPeelWholechromInference(unittest.TestCase):
    def test_unit_weights_reproduce_wholechrom_pass1(self):
        """(a) beta = gamma = 1: the restricted re-decode keeps the whole-chromosome pass-1 path exactly."""
        m, (data, rb) = _model(), _data(N=6, T=16)              # 2 contigs x 3 windows
        with _route(True):
            off = _infer(m, data, rb, decode="wholechrom")
            for it in (1, 2, 3):
                unit = _infer(m, data, rb, decode="wholechrom", peel=dict(beta=1.0, gamma=1.0, iters=it))
                for x, y in zip(off, unit):
                    np.testing.assert_array_equal(x, y)

    def test_peel_specs_factor_equals_lattice(self):
        """(b) every peel spec (fixed weights and density levels), one and several windows per contig: the default
        factorised whole-chromosome decode == the full whole-chromosome pair lattice. (The per-window inference
        decode this test used to compare against was removed; the window-level peel primitive is compared on one
        window in TestPeelWholechromSynthetic.test_one_window_equals_peel_decode.)"""
        m = _model()
        with torch.no_grad():
            m.log_xo_scale.fill_(-3.0)                          # switch costs > 0 (factorised decode is exact)
        for N in (2, 6):
            data, rb = _data(N=N, T=16)
            with _route(True):
                for pk in (dict(beta=1.0, gamma=1.0), dict(beta=0.3, gamma=2.0, iters=1),
                           dict(beta=0.0, gamma=3.0, iters=2), dict(levels=[(1e9, 0.5, 1.5, 2)])):
                    lat = _infer(m, data, rb, peel=pk, hap_decode="lattice")
                    fac = _infer(m, data, rb, peel=pk)
                    for x, y in zip(lat, fac):
                        np.testing.assert_array_equal(x, y)

    def test_not_hybrid_untouched(self):
        m, (data, rb) = _model(), _data(N=6, T=16)
        with _route(False):
            off = _infer(m, data, rb, decode="wholechrom")
            on = _infer(m, data, rb, decode="wholechrom", peel=dict(beta=0.0, gamma=3.0, iters=2))
        for x, y in zip(off, on):
            np.testing.assert_array_equal(x, y)


class TestPeelWholechromSynthetic(TestPeelSynthetic):
    """The peel synthetic case (pair decode (0,2) wrong, peel (0,1) right) laid out as one contig of two
    100-row windows: the whole-chromosome peel fixes it the same way, and equals per-window peel on one window."""

    def _wc(self, emis, tern, nwin, **kw):
        m = self.m
        T = emis.shape[1] // nwin
        E = emis.reshape(nwin, T, -1)
        C = self.c.reshape(nwin, T)
        V = torch.zeros(nwin, int(max(m.newf1.max(), m.newf2.max())) + 1)
        I = torch.zeros(nwin, E.shape[-1])
        contig = np.zeros(nwin, np.int64)
        p1 = _viterbi_wholechrom(m, E, C, V, I, contig, "cpu")
        tn = tern.reshape(nwin, T, -1).numpy()
        return p1, peel_decode_wholechrom(m, E, C, V, I, contig, "cpu", tn, p1, **kw)

    def test_wholechrom_peel_right(self):
        m = self.m
        p1, p2 = self._wc(self.emis, self.tern, 2, beta=0.0, gamma=1.0, iters=1)
        self.assertTrue(torch.all(p1 == int(m.pair_table[0, 2])))
        self.assertTrue(torch.all(p2 == int(m.pair_table[0, 1])))
        _, p3 = self._wc(self.emis, self.tern, 2, beta=0.0, gamma=1.0, iters=2)
        self.assertTrue(torch.all(p3 == int(m.pair_table[0, 1])))

    def test_one_window_equals_peel_decode(self):
        m = self.m
        for kw in (dict(beta=0.0, gamma=1.0, iters=1), dict(beta=0.5, gamma=1.5, iters=2), dict(beta=1.0, gamma=1.0)):
            p1, p2 = self._wc(self.emis, self.tern, 1, **kw)
            q1 = m.crf_decode(self.emis, self.c)
            q2 = peel_decode(m, self.emis, self.c, self.tern, q1, **kw)
            self.assertTrue(torch.equal(p1, q1.reshape(-1)))
            self.assertTrue(torch.equal(p2, q2.reshape(-1)))


if __name__ == "__main__":
    unittest.main()
