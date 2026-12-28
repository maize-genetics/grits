"""The fused GPU row recursions (wholechrom_fast) give exactly the torch row steps' results: the same paths, the
same final scores and the same backpointers, on random lattices with many exact ties, padded sequences, every
optional emission term, GPU and CPU backpointers. CUDA + Triton only (skipped otherwise)."""
import types
import unittest

import torch

import python.crf.train_diploid_indel as tdi
from python.crf import wholechrom_fast as wcf

CUDA = torch.cuda.is_available() and wcf.triton is not None


def _q(x, step=0.25):
    return torch.round(x / step) * step                       # coarse grid: many exactly tied scores


def _state(B, T, K, seed, lw=True, lq=True, dos=True, nonull=False, rowwise=True, ties=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    q = _q if ties else (lambda x: x)
    pf = dict(ll=q(r(B, T, K) * 2 - 1), lw=q(r(B, T, K)) if lw else None,
              log_g=q(-r(B, T, 1).abs()), log_1mg=q(-r(B, T, 1).abs() - 1),
              lq=(q(-r(B, T, 1).abs()), q(-r(B, T, 1).abs())) if lq else None,
              dos=(q(r(B, T, 1).abs()), torch.randint(0, 2, (B, T, K), generator=g),
                   torch.log_softmax(q(r(B, T, 3)), -1)) if dos else None,
              la=(q(-r(B, T, K).abs() - 1) if rowwise else q(-r(B, K).abs() - 1)),
              aw=(q(r(B, T).abs()) if rowwise else q(r(B).abs())), nonull=nonull, homo=False, Kf=K - 1)
    c = q(r(B, T).abs() * 3 + 0.5)
    valid = torch.ones(B, T, dtype=torch.bool)
    for b in range(1, B):
        valid[b, T - 3 * b:] = False                         # padded batch of sequences of different lengths
    return pf, c, valid


def _model(pf, hs=(0.6, 0.8), sb=0.25):
    return types.SimpleNamespace(_pf=pf, stay_bonus=torch.tensor(sb), _hs_scalars=hs)


def _to(pf, dev):
    out = {}
    for k, v in pf.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev)
        elif isinstance(v, tuple):
            out[k] = tuple(x.to(dev) for x in v)
        else:
            out[k] = v
    return out


@unittest.skipUnless(CUDA, "needs CUDA and Triton")
class TestFusedEqualsTorch(unittest.TestCase):
    def _both(self, fn):
        saved = wcf.ENABLED
        try:
            wcf.ENABLED = False
            ref = fn()
            wcf.ENABLED = True
            fast = fn()
        finally:
            wcf.ENABLED = saved
        return ref, fast

    def _scan_both(self, monkey_fn):
        """Also compare the raw (delta, bp) of the scans."""
        rec = []
        orig_t, orig_f = tdi._viterbi_scan, wcf.scan

        def wt(*a, **k):
            out = orig_t(*a, **k); rec.append(("torch", out)); return out

        def wf(*a, **k):
            out = orig_f(*a, **k); rec.append(("fast", out)); return out
        tdi._viterbi_scan, wcf.scan = wt, wf
        try:
            ref, fast = self._both(monkey_fn)
        finally:
            tdi._viterbi_scan, wcf.scan = orig_t, orig_f
        t = [o for n, o in rec if n == "torch"]
        f = [o for n, o in rec if n == "fast"]
        self.assertEqual(len(t), len(f))
        for (d1, b1), (d2, b2) in zip(t, f):
            self.assertTrue(torch.equal(d1.float().cpu(), d2.float().cpu()), "final scores differ")
            self.assertTrue(torch.equal(b1.long().cpu(), b2.long().cpu()), "backpointers differ")
        return ref, fast

    def test_factor(self):
        for K in (3, 6, 17, 40):
            for seed, kw in enumerate([dict(), dict(lw=False), dict(lq=False, dos=False), dict(nonull=True),
                                       dict(rowwise=False), dict(ties=False)]):
                pf, c, valid = _state(4, 70, K, seed + 10 * K, **kw)
                pf, c, valid = _to(pf, "cuda"), c.cuda(), valid.cuda()
                m = _model(pf)
                ref, fast = self._scan_both(lambda: tdi.hap_factor_pair_viterbi(m, c, valid=valid))
                for x, y in zip(ref, fast):
                    self.assertTrue(torch.equal(x, y), f"K={K} {kw}")

    def test_all_tied(self):
        """Every founder identical (all scores tied): the tie rules alone decide every backpointer."""
        for K in (4, 13):
            pf, c, valid = _state(3, 60, K, 1)
            for k in ("ll", "lw", "la"):
                pf[k] = torch.zeros_like(pf[k])
            pf["dos"] = (pf["dos"][0], torch.zeros_like(pf["dos"][1]), pf["dos"][2])
            pf, c, valid = _to(pf, "cuda"), c.cuda(), valid.cuda()
            m = _model(pf)
            ref, fast = self._scan_both(lambda: tdi.hap_factor_pair_viterbi(m, c, valid=valid))
            for x, y in zip(ref, fast):
                self.assertTrue(torch.equal(x, y))
            E = tdi.pf_slice_emission(m, None)
            ref, fast = self._scan_both(lambda: tdi.hap_homo_viterbi(m, E, c, valid=valid))
            self.assertTrue(torch.equal(ref, fast))
            f = torch.zeros(3, 60, dtype=torch.long, device="cuda"); f[:, 30:] = 1
            E = tdi.pf_slice_emission(m, f)
            ref, fast = self._scan_both(lambda: tdi.hap_slice_viterbi(m, E, c, f, valid=valid))
            self.assertTrue(torch.equal(ref, fast))

    def test_factor_cpu_backpointers_and_chunks(self):
        K = 7
        pf, c, valid = _state(3, 300, K, 5)
        pf, c, valid = _to(pf, "cuda"), c.cuda(), valid.cuda()
        m = _model(pf)
        saved = wcf.ROW_BYTES
        try:
            wcf.ROW_BYTES = 1                                 # smallest chunks (64 rows): state carried over
            ref, fast = self._scan_both(lambda: tdi.hap_factor_pair_viterbi(m, c, valid=valid, bp_device="cpu"))
        finally:
            wcf.ROW_BYTES = saved
        for x, y in zip(ref, fast):
            self.assertTrue(torch.equal(x, y))

    def test_homo(self):
        for K in (2, 5, 26, 89):
            for seed, kw in enumerate([dict(), dict(rowwise=False), dict(ties=False)]):
                pf, c, valid = _state(3, 80, K, seed + K, **kw)
                pf, c, valid = _to(pf, "cuda"), c.cuda(), valid.cuda()
                m = _model(pf)
                E = tdi.pf_slice_emission(m, None)
                ref, fast = self._scan_both(lambda: tdi.hap_homo_viterbi(m, E, c, valid=valid))
                self.assertTrue(torch.equal(ref, fast), f"K={K} {kw}")

    def test_slice(self):
        for K in (3, 5, 26, 89):
            for seed, kw in enumerate([dict(), dict(rowwise=False), dict(ties=False), dict(nonull=True)]):
                pf, c, valid = _state(3, 80, K, seed + 3 * K, **kw)
                g = torch.Generator().manual_seed(seed)
                f = torch.randint(0, K, (3, 80), generator=g)
                f = torch.where(torch.rand(3, 80, generator=g) < 0.7, f[:, :1].expand(3, 80), f)   # runs + changes
                pf, c, valid, f = _to(pf, "cuda"), c.cuda(), valid.cuda(), f.cuda()
                m = _model(pf)
                E = tdi.pf_slice_emission(m, f) * 0.5
                ref, fast = self._scan_both(lambda: tdi.hap_slice_viterbi(m, E, c, f, valid=valid))
                self.assertTrue(torch.equal(ref, fast), f"K={K} {kw}")

    def test_backtrace(self):
        """The GPU backtrace (long sequences) equals the CPU loops."""
        g = torch.Generator().manual_seed(3)
        for dt in (torch.int16, torch.int32):
            bp = torch.randint(0, 50, (5000, 3, 50), generator=g).to(dt)
            last = torch.randint(0, 50, (3,), generator=g)
            ref = torch.from_numpy(tdi._np_backtrace(bp.numpy(), last.numpy().astype("int64")))
            self.assertTrue(torch.equal(wcf.backtrace(bp.cuda(), last.cuda()).cpu(), ref))
            self.assertTrue(torch.equal(tdi._backtrace(bp.cuda(), last.cuda(), "cpu"), ref))

    def test_decode_batch_with_peel(self):
        """hap_decode_batch mode factor + peel passes (the whole-chromosome sequence decode) end to end."""
        K = 9
        pf, c, valid = _state(4, 120, K, 3)
        pf, c, valid = _to(pf, "cuda"), c.cuda(), valid.cuda()
        m = _model(pf)
        tern = torch.randint(-1, 2, (4, 120, K - 1), device="cuda").float()
        for hybrid in (False, True):
            ref, fast = self._both(lambda: tdi.hap_decode_batch(m, c, tern, hybrid=hybrid, peel_cfg=(0.5, 1.5, 2),
                                                                mode="factor", valid=valid))
            for x, y in zip(ref, fast):
                self.assertTrue(torch.equal(x, y), f"hybrid={hybrid}")


if __name__ == "__main__":
    unittest.main()
