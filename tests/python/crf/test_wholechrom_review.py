"""Review follow-ups of the whole-chromosome factorised decode (pull request `wholechrom-only`):
1. route=True without knockout "homoroute": the factorised decode searches the same pairs as the full lattice
   (the homozygous-only restriction applies only when "homoroute" asks for it);
2. switch costs that break the factorised decode's assumptions (xo_gap over long gaps, hap_switch with
   2 * two < one) raise FactorisedDecodeAssumptionError instead of giving a silently wrong path, and the full
   whole-chromosome lattice still decodes them (no per-window anything);
3. on the CPU the decode batches count the backpointers against the memory budget."""
import unittest
import unittest.mock

import numpy as np
import torch

import python.crf.train_diploid_indel as tdi
from python.crf.train_diploid_indel import infer_real_founder_pairs
from tests.python.crf.test_hap_decode import _data, _route
from tests.python.crf.test_hap_wholechrom import PEEL, _m

K = 5


def _het_rows(lo, hi):
    return int((lo != hi).sum())


class TestRouteWithoutHomoroute(unittest.TestCase):
    def test_nonhybrid_route_factor_equals_lattice(self):
        """Router says not hybrid, no knockout: factorised == lattice, and het pairs are allowed (the old factorised
        path decoded homozygous pairs only here, unlike the lattice)."""
        het_seen = 0
        for seed in range(4):
            m = _m(K, seed)
            data, rb = _data(K, N=6, T=24, seed=seed + 50)
            with _route(False):
                lat = infer_real_founder_pairs(m, data, K, device="cpu", route=True, row_bin=rb,
                                               hap_decode="lattice")
                fac = infer_real_founder_pairs(m, data, K, device="cpu", route=True, row_bin=rb)
                items = []
                infer_real_founder_pairs(m, data, K, device="cpu", route=True, row_bin=rb, wholechrom_defer=items)
            pooled = tdi.hap_decode_wholechrom_multi(m, items, "cpu")[0]
            for x, y, z in zip(lat, fac, pooled):
                np.testing.assert_array_equal(x, y, err_msg=f"seed {seed}")
                np.testing.assert_array_equal(x, z, err_msg=f"seed {seed} pooled")
            het_seen += _het_rows(*lat)
        self.assertGreater(het_seen, 0, "fixture must have het calls, else it cannot tell the two behaviours apart")

    def test_homoroute_still_restricts(self):
        """knockout="homoroute" on a router non-hybrid: both decoders give homozygous pairs only, identically."""
        for seed in range(2):
            m = _m(K, seed)
            data, rb = _data(K, N=6, T=24, seed=seed + 50)
            with _route(False):
                kw = dict(device="cpu", route=True, row_bin=rb, knockout="homoroute", preset="placedfix_hetdel_hs_peel")
                lat = infer_real_founder_pairs(m, data, K, hap_decode="lattice", **kw)
                fac = infer_real_founder_pairs(m, data, K, **kw)
            for x, y in zip(lat, fac):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(_het_rows(*fac), 0)


class TestFactorAssumptions(unittest.TestCase):
    def test_default_costs_pass(self):
        """The default costs of the test models satisfy the check (the factorised default decode runs)."""
        m = _m(K, 0)
        data, rb = _data(K, N=6, T=24, seed=3)
        with _route(True):
            infer_real_founder_pairs(m, data, K, device="cpu", route=True, row_bin=rb, knockout="homoroute",
                                     preset="placedfix_hetdel_hs_peel")

    def test_xo_gap_negative_costs_raise(self):
        m = _m(K, 1)
        data, rb = _data(K, N=6, T=24, seed=4)
        kw = dict(device="cpu", route=True, row_bin=rb, knockout="homoroute", xo_gap=2e-3)   # gaps 1e6 x the scale
        with _route(True):
            with self.assertRaises(tdi.FactorisedDecodeAssumptionError) as cm:
                infer_real_founder_pairs(m, data, K, **kw)
            self.assertIn('hap_decode="lattice"', str(cm.exception))
            self.assertNotIsInstance(cm.exception, tdi.PerWindowDecodeRemovedError)
            lo, hi = infer_real_founder_pairs(m, data, K, hap_decode="lattice", **kw)
        self.assertEqual(lo.shape, data.shape[:2])

    def test_hap_switch_two_below_half_one_raises(self):
        m = _m(K, 2)
        data, rb = _data(K, N=6, T=24, seed=5)
        kw = dict(device="cpu", route=True, row_bin=rb, knockout="homoroute", hap_switch=dict(one=1.0, two=0.1))
        with _route(True):
            with self.assertRaises(tdi.FactorisedDecodeAssumptionError):
                infer_real_founder_pairs(m, data, K, **kw)
            with self.assertRaises(tdi.FactorisedDecodeAssumptionError):     # pooled multi-sample path too
                items = []
                infer_real_founder_pairs(m, data, K, wholechrom_defer=items, **kw)
                tdi.hap_decode_wholechrom_multi(m, items, "cpu")
            infer_real_founder_pairs(m, data, K, hap_decode="lattice", **kw)
            # 2 * two == one is still exact (a two-haplotype switch never beats a one-haplotype one)
            kw["hap_switch"] = dict(one=1.0, two=0.5)
            lat = infer_real_founder_pairs(m, data, K, hap_decode="lattice", peel=PEEL, **kw)
            fac = infer_real_founder_pairs(m, data, K, peel=PEEL, **kw)
        for x, y in zip(lat, fac):
            np.testing.assert_array_equal(x, y)

    def test_check_is_needed(self):
        """With the check switched off, costs that break it make the factorised path differ from the exact lattice
        (so the check guards a real failure, not a cosmetic one)."""
        diff = 0
        with unittest.mock.patch.object(tdi, "check_factor_assumptions", lambda *a, **k: None):
            for seed in range(6):
                m = _m(K, seed)
                data, rb = _data(K, N=6, T=24, seed=seed + 60)
                kw = dict(device="cpu", route=True, row_bin=rb, knockout="homoroute", xo_gap=2e-3)   # c < 0
                with _route(True):
                    lat = infer_real_founder_pairs(m, data, K, hap_decode="lattice", **kw)
                    fac = infer_real_founder_pairs(m, data, K, **kw)
                diff += sum(int((x != y).sum()) for x, y in zip(lat, fac))
        self.assertGreater(diff, 0)

    def test_check_unit(self):
        c = torch.tensor([[5.0, 1.0, 0.5]])
        la = torch.log(torch.tensor([[0.5, 0.3, 0.2]]))
        aw = torch.tensor([1.0])
        tdi.check_factor_assumptions(c, la, aw, 1.0, 2.0, 2.0)
        with self.assertRaises(tdi.FactorisedDecodeAssumptionError):
            tdi.check_factor_assumptions(c, la, aw, 1.0, 0.2, 2.0)          # (a) s2 < s1
        with self.assertRaises(tdi.FactorisedDecodeAssumptionError):
            tdi.check_factor_assumptions(-c, la, aw, 1.0, 2.0, 2.0)         # negative cost
        # an offending row past the sequence end (valid False) is ignored; row 0 (no transition) never counts
        tdi.check_factor_assumptions(torch.tensor([[-9.0, 1.0, -9.0]]), la, aw, 1.0, 2.0, 2.0,
                                     valid=torch.tensor([[True, True, False]]))


class TestCpuBatchBudget(unittest.TestCase):
    def test_cpu_batches_count_backpointers(self):
        Kb = 25
        P = Kb * (Kb + 1) // 2
        per_row = 2 * P + 36 * Kb + 64
        lengths = [1000, 900, 800, 700, 600, 500]
        budget = 3.5 * 1000 * per_row                     # room for 3 sequences of the longest length
        got = tdi._wholechrom_batches(lengths, Kb, "cpu", budget=budget)
        self.assertEqual([b for _, b in got], [None] * len(got))
        self.assertEqual(sorted(i for idx, _ in got for i in idx), list(range(len(lengths))))
        for idx, _ in got:
            L = max(lengths[i] for i in idx)
            self.assertLessEqual(len(idx) * L * per_row, budget)
        self.assertEqual([len(idx) for idx, _ in got], [3, 3])

    def test_gpu_rule_unchanged(self):
        """On a GPU device the rule is as before: CPU backpointers when that allows a larger batch."""
        Kb = 25
        P = Kb * (Kb + 1) // 2
        in_row = 36 * Kb + 64
        got = tdi._wholechrom_batches([1000, 1000], Kb, "cuda", budget=1.5 * 1000 * (2 * P + in_row))
        self.assertEqual(got, [([0, 1], "cpu")])


if __name__ == "__main__":
    unittest.main()
