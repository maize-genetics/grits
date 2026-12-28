"""Guards for the decoding invariant: GRITS decodes WHOLE CHROMOSOMES ONLY (decision of 2026-12-21; CLAUDE.md,
section "Decoding invariant: whole chromosome only"). If one of these tests fails, a per-window decode (mode,
default or fallback) has been reintroduced. Do not weaken or delete them without an explicit decision of the
project owner.

  (a) the default inference call decodes whole chromosomes: a two-window chromosome where a per-window decode
      would restart at the window edge gets the whole-chromosome answer;
  (b) every way of asking for the removed per-window decode raises, and so does a missing row_bin (no fallback);
  (c) the public entry points (the run-sample skill's decode_sample.py, the eval drivers, the grape hand-off
      script) route through the whole-chromosome decode: no window-level primitive is reachable from them.
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

import python.crf.train_diploid_indel as tdi
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, infer_real_founder_pairs

REPO = Path(__file__).resolve().parents[3]

# window-level decode primitives: training-time validation / lattice tests only, never real-data inference
WINDOW_PRIMITIVES = ("crf_decode", "_peel_decode_window", "_peel_redecode_window", "crf_viterbi_prior")


def _model(K=3, emission="likelihood"):
    torch.manual_seed(0)
    m = GRITSCRFDiploidIndel(num_parents=K, d_model=16, n_heads=2, n_layers=1, emission=emission,
                             pair_emission="mixture", time_local_emis=True, founder_affinity=True,
                             tie_aware_loss=True, supervised_heads="stage2")
    return m.eval()


def _forbid_window_primitives():
    """Patch every window-level decode primitive to fail the test if inference calls it."""
    def boom(name):
        def f(*a, **k):
            raise AssertionError(f"per-window decode primitive {name} called from inference")
        return f
    ps = [mock.patch.object(GRITSCRFDiploidIndel, "crf_decode", boom("crf_decode"))]
    ps += [mock.patch.object(tdi, n, boom(n)) for n in WINDOW_PRIMITIVES[1:]]
    return ps


class _Patches:
    def __init__(self, ps):
        self.ps = ps

    def __enter__(self):
        for p in self.ps:
            p.__enter__()

    def __exit__(self, *e):
        for p in reversed(self.ps):
            p.__exit__(*e)


def _not_hybrid():
    real = tdi.route_real_sample

    def f(M, row_bin, informative_max=12):
        r = real(M, row_bin, informative_max)
        r["hybrid"], r["in_panel"] = False, True
        return r
    return mock.patch.object(tdi, "route_real_sample", f)


class TestDefaultIsWholeChromosome(unittest.TestCase):
    """(a) Founder 0 explains window 1 and all but the first 3 rows of window 2; those 3 rows favour founder 1.
    The evidence is set so that one founder change costs less than those 3 rows gain but two changes cost more:
    a decode that restarts at the window edge calls founder 1 there (one change: 1 -> 0), a whole-chromosome
    decode keeps founder 0 (leaving and coming back costs two). The same data with each window on its own contig
    (which IS a per-window decode) must give the restart; the default call on one contig must not."""

    K, T = 3, 16

    def _setup(self):
        K, T = self.K, self.T
        m = _model(K)
        tern = np.full((2, T, K), 0.0, np.float32)
        tern[0, :, 0] = 1
        tern[1, 3:, 0] = 1
        tern[1, :3, 1] = 1
        dist = np.zeros((2, T, K), np.float32)
        cnt = np.ones((2, T, K), np.float32)
        data = np.concatenate([tern, np.zeros((2, T, 2), np.float32), dist, cnt], -1)
        pos = np.arange(2 * T, dtype=np.int64).reshape(2, T) * 1000
        one_contig = pos
        two_contigs = pos + (np.array([[0], [1]], np.int64) << 40)
        kw = dict(device="cpu", route=True, knockout="homoroute,gate1,nonull,xofix=1.0")
        m.xo_placement = False                       # uniform switch cost along the window
        with torch.no_grad():
            m.aff_w.fill_(0.0)                       # no founder prior: only reads and switch costs
        cap = {}
        real = tdi.hap_decode_wholechrom

        def spy(model, pfs, C, *a, **k):
            cap["c"] = C
            return real(model, pfs, C, *a, **k)
        with _not_hybrid(), mock.patch.object(tdi, "hap_decode_wholechrom", spy):
            infer_real_founder_pairs(m, data, K, row_bin=one_contig, **kw)
        c = cap["c"][:, 1:]
        self.assertLess(float(c.max() - c.min()), 1e-4)
        # a homozygous founder change costs S = 2c + stay_bonus relative to staying (both haplotypes switch)
        S = 2 * float(c.mean()) + float(m.stay_bonus)
        self.assertGreater(S, 0.1)
        d = 1.5 * S / 3                              # 3 rows x d = 1.5 S: worth one change, not two
        with torch.no_grad():
            m.tern_loglik.copy_(torch.tensor([-d, -d, 0.0]))    # MATCH 0, DIV / DEL -d per row
        return m, data, one_contig, two_contigs, kw

    def test_default_call_does_not_restart_at_window_edge(self):
        m, data, one, two, kw = self._setup()
        with _not_hybrid():
            lo_w, hi_w = infer_real_founder_pairs(m, data, self.K, row_bin=two, **kw)     # = per-window decode
            with _Patches(_forbid_window_primitives()):
                lo, hi = infer_real_founder_pairs(m, data, self.K, row_bin=one, **kw)      # the default call
                lo_l, hi_l = infer_real_founder_pairs(m, data, self.K, row_bin=one, hap_decode="lattice", **kw)
        self.assertEqual(lo_w[1, :3].tolist(), [1, 1, 1], "control: restarting at the window edge calls founder 1")
        self.assertTrue((lo == 0).all() and (hi == 0).all(), f"default decode restarted at the window edge:\n{lo}")
        np.testing.assert_array_equal(lo, lo_l)
        np.testing.assert_array_equal(hi, hi_l)


class TestPerWindowRemoved(unittest.TestCase):
    """(b) every request of the removed per-window decode raises a clear error; no fallback."""

    def setUp(self):
        self.m = _model(3)
        rng = np.random.default_rng(0)
        N, T, K = 2, 16, 3
        tern = rng.integers(-1, 2, (N, T, K)).astype(np.float32)
        self.data = np.concatenate([tern, np.zeros((N, T, 2), np.float32), np.zeros((N, T, K), np.float32),
                                    np.ones((N, T, K), np.float32)], -1)
        self.rb = (np.arange(N * T, dtype=np.int64) * 1000).reshape(N, T)

    def test_removed_modes_raise_with_pointer_to_claude_md(self):
        kw = dict(device="cpu", row_bin=self.rb)
        for dec in ("viterbi", "marginal", "window", "per-window", "tiled"):
            with self.assertRaises(tdi.PerWindowDecodeRemovedError) as cm:
                infer_real_founder_pairs(self.m, self.data, 3, decode=dec, **kw)
            msg = str(cm.exception)
            self.assertIn("removed on purpose", msg)
            self.assertIn("Decoding invariant: whole chromosome only", msg)
            self.assertIn("CLAUDE.md", msg)
        for bad in (dict(hap_decode=dict(mode="alt")), dict(hap_decode=dict(mode="shortlist")),
                    dict(preset="placedfix_hetdel_hs_peel_haptrack"), dict(preset="placedfix_hetdel_hs_peel_hapshort16"),
                    dict(posterior={})):
            with self.assertRaises(tdi.PerWindowDecodeRemovedError):
                infer_real_founder_pairs(self.m, self.data, 3, **bad, **kw)
        # the private recipe too
        with self.assertRaises(tdi.PerWindowDecodeRemovedError):
            tdi._infer_real_founder_pairs(self.m, self.data, 3, decode="viterbi", **kw)

    def test_no_fallback_without_row_bin(self):
        with self.assertRaises(ValueError) as cm:
            infer_real_founder_pairs(self.m, self.data, 3, device="cpu")
        self.assertIn("row_bin is required", str(cm.exception))
        self.assertIn("no per-window", str(cm.exception))

    def test_default_decode_argument_is_wholechrom(self):
        import inspect
        self.assertEqual(inspect.signature(tdi._infer_real_founder_pairs).parameters["decode"].default, "wholechrom")
        self.assertNotIn("placedfix_hetdel_hs_peel_haptrack", tdi.INFERENCE_PRESETS)
        self.assertNotIn("placedfix_hetdel_hs_peel_hapshort16", tdi.INFERENCE_PRESETS)

    def test_models_without_heads_decode_whole_chromosomes(self):
        """Old (no supervised heads) models: the plain pair lattice per contig, never the window kernel."""
        torch.manual_seed(0)
        m = GRITSCRFDiploidIndel(num_parents=3, d_model=16, n_heads=2, n_layers=1).eval()
        calls = []
        real = tdi._viterbi_wholechrom_plain

        def spy(*a, **k):
            calls.append(1)
            return real(*a, **k)
        with mock.patch.object(tdi, "_viterbi_wholechrom_plain", spy), _Patches(_forbid_window_primitives()):
            lo, hi = infer_real_founder_pairs(m, self.data[..., :3 * 2 + 2], 3, device="cpu", row_bin=self.rb)
        self.assertEqual(calls, [1])
        self.assertEqual(lo.shape, (2, 16))


def _static_calls(path):
    """Names of every called function / attribute in a Python file (static, no import)."""
    tree = ast.parse(Path(path).read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            out.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None))
    return out


def _decode_kwargs(path):
    """Values given to decode= in every call of a Python file."""
    tree = ast.parse(Path(path).read_text())
    vals = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            for kw in n.keywords:
                if kw.arg == "decode" and isinstance(kw.value, ast.Constant):
                    vals.append(kw.value.value)
    return vals


# public inference / evaluation entry points: they must reach the decoder ONLY through infer_real_founder_pairs
ENTRY_POINTS = [
    ".claude/skills/grits-run-sample/scripts/decode_sample.py",
    "experiments/simval-corpus/scripts/fast_eval_ckpt.py",
    "experiments/simval-corpus/scripts/simval_eval_indel.py",
    "experiments/het-del-emission/scripts/hetdel_eval.py",
    "experiments/grape-training-set/exact_settings/grape_decode.py",
    "experiments/peel-wholechrom/decode_modes.py",
    "experiments/peel-wholechrom/eval_wgs_modes.py",
    "experiments/wholechrom-only/wo_decode.py",
]


class TestEntryPointsRouteThroughWholeChromosome(unittest.TestCase):
    """(c) static: every entry point calls infer_real_founder_pairs and no window-level primitive, and never
    passes a per-window decode=; dynamic: the skill's decode_sample.py end to end on a tiny checkpoint, with every
    window-level primitive patched to fail, decodes through the whole-chromosome path."""

    def test_static(self):
        for rel in ENTRY_POINTS:
            p = REPO / rel
            if not p.exists():
                continue
            with self.subTest(entry=rel):
                calls = _static_calls(p)
                self.assertIn("infer_real_founder_pairs", calls)
                bad = calls & set(WINDOW_PRIMITIVES + ("_dcrf_viterbi", "_dcrf_marginal", "hap_decode_batch",
                                                       "peel_decode", "peel_redecode"))
                self.assertFalse(bad, f"{rel} calls window-level decode primitives {bad}")
                self.assertTrue(all(v == "wholechrom" for v in _decode_kwargs(p)), _decode_kwargs(p))
        sh = (REPO / "experiments/grape-training-set/exact_settings/run_grits_grape.sh").read_text()
        for line in sh.splitlines():
            if "DEC_OPTS=(" in line:
                self.assertIn("--decode wholechrom", line)

    def test_decode_sample_end_to_end(self):
        K = 3
        torch.manual_seed(0)
        m = GRITSCRFDiploidIndel(num_parents=K, d_model=16, n_heads=2, n_layers=1, emission="likelihood_dist",
                                 pair_emission="mixture", time_local_emis=True, founder_affinity=True,
                                 tie_aware_loss=True, supervised_heads="stage2", extra_heads=True)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ck = td / "tiny.ckpt"
            torch.save({"state_dict": m.state_dict(), "hyper_parameters": dict(m.hparams),
                        "pytorch-lightning_version": "2.0.0"}, ck)
            d = td / "out"
            d.mkdir()
            N, T = 4, 512
            rng = np.random.default_rng(2)
            tern = rng.choice([-1, 0, 1], (N, T, K), p=[0.1, 0.5, 0.4]).astype(np.float32)
            data = np.concatenate([tern, np.zeros((N, T, 2), np.float32), rng.integers(-1, 60, (N, T, K)),
                                   rng.integers(0, 3, (N, T, K))], -1).astype(np.float32)
            np.save(d / "windowed_k25native_wcount.npy", data)
            pd.DataFrame({"gameteIndex": range(K), "sampleName": ["A", "B", "C"]}).to_csv(
                d / "raw.npy.gametes.tsv", sep="\t", index=False)
            bins = pd.DataFrame({"contig": ["chr1"] * (2 * T) + ["chr2"] * (2 * T),
                                 "bin": list(range(0, 2 * T * 8, 8)) * 2})
            bins.to_csv(d / "raw.npy.bins.tsv", sep="\t", index=False)
            seen = []
            real = tdi.hap_decode_wholechrom

            def spy(model, pfs, C, contig, *a, **k):
                seen.append(sorted(set(np.asarray(contig).tolist())))
                return real(model, pfs, C, contig, *a, **k)
            script = REPO / ".claude/skills/grits-run-sample/scripts/decode_sample.py"
            argv = ["decode_sample.py", "--dir", str(d), "--sample", "S", "--ckpt", str(ck), "--device", "cpu",
                    "--threads", "1"]
            import runpy
            with mock.patch.object(sys, "argv", argv), mock.patch.object(tdi, "hap_decode_wholechrom", spy), \
                    _Patches(_forbid_window_primitives()):
                runpy.run_path(str(script), run_name="__main__")
            self.assertEqual(seen, [[0, 1]], "decode_sample.py must decode both chromosomes as whole paths")
            self.assertTrue((d / "bed").is_dir())      # (an untrained model may call only the null founder)
            self.assertIn("whole-chromosome decode", (d / "decode_summary.txt").read_text())


if __name__ == "__main__":
    unittest.main()
