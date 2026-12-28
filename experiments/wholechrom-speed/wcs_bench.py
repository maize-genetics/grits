#!/usr/bin/env python
"""Whole-chromosome decode speed: time / profile / save the calls of one GRITS checkout on a fixed set of samples.

  wcs_bench.py run --repo REPO --out DIR CASE [CASE ...] [--profile] [--repeat 1] [--set fast=0]
  wcs_bench.py compare DIR_REF DIR_NEW [--out TSV]

CASE (one sample, decoded by infer_real_founder_pairs with that sample's production settings):
  maize:<dataset>:<individual>:<depth>   maize eval corpus (emE inputs), released checkpoint, preset
                                         placedfix_hetdel_hs_peel, route + knockout homoroute (= fast_eval_ckpt / WCP)
  k88:<row key>                          88-founder lo88 row (restricted-decode inputs), oracle route, same preset
                                         (= wo_decode.py k88 / WCP)
  grape:<run dir>                        grape hand-off decode folder (windowed.npy, map.tsv), grape-v2wgs ckpt,
                                         whole chromosome without peel (= run_grits_grape.sh default / wo_timing.py)
  grapewgs:<individual dir>              simulated grape whole-genome individual (chroms.npz), grape-v2wgs ckpt,
                                         arm wc (= eval_wgs_modes.py wc --hapfactor)
Writes DIR/<case-slug>.npz (lo, hi int16 [N,T], own bool) and DIR/<case-slug>.json (seconds, peak GPU GB, per-stage
profile with --profile: CUDA-synchronised wall seconds per wrapped function, inclusive).
"""
import argparse
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(os.environ.get("GRITS_WORKDIR", "/local/workdir/zrm22/HackathonJun2026/grits_workdir"))
MAIZE_CK = "/workdir/shared_files/grits_model/v6cfullfe-stage2B/last.ckpt"
GRAPE_CK = W / "grape/models/checkpoints/grape-v2wgs-stage2/last.ckpt"
PROFILED = ["model.forward", "pooled_affinity", "route_real_sample", "_wholechrom_sequences", "hap_decode_sequences",
            "hap_factor_pair_viterbi", "hap_homo_viterbi", "hap_slice_viterbi", "pf_slice_emission",
            "phase_pair_path", "peel_fixed_track", "_backtrace", "_viterbi_scan", "_wholechrom_batches"]


def slug(case):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", case.split(":", 1)[0] + "_" + Path(case.split(":", 1)[1]).name
                  if case.startswith(("grape:", "grapewgs:")) else case.replace(":", "_"))


class Profiler:
    def __init__(self, torch):
        self.torch, self.t, self.n, self.depth = torch, {}, {}, {}

    def wrap(self, name, fn):
        torch = self.torch

        def w(*a, **k):
            cuda = torch.cuda.is_available()
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.depth[name] = self.depth.get(name, 0) + 1
            try:
                return fn(*a, **k)
            finally:
                self.depth[name] -= 1
                if cuda:
                    torch.cuda.synchronize()
                if self.depth[name] == 0:              # recursion-safe: count the outermost call only
                    self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0
                    self.n[name] = self.n.get(name, 0) + 1
        return w


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repo", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--profile", action="store_true")
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--skip-existing", action="store_true")
    r.add_argument("--cprofile", action="store_true", help="also write DIR/<case>.cprof.txt (last repeat, top 40)")
    r.add_argument("--set", nargs="*", default=[], help="module attributes to set, NAME=python-literal")
    r.add_argument("cases", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("ref"); c.add_argument("new"); c.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "compare":
        return compare(a)
    repo = Path(a.repo).resolve()
    sys.path[:0] = [str(repo / "src"), str(repo)]
    import torch
    import python.crf.train_diploid_indel as tdi
    assert Path(tdi.__file__).resolve().is_relative_to(repo), tdi.__file__
    for s in a.set:
        k, v = s.split("=", 1)
        setattr(tdi, k, eval(v))
    sys.path.insert(0, str(repo / "experiments/simval-corpus/scripts"))
    import heldout_assembly_eval as hae
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    models = {}
    prof = Profiler(torch) if a.profile else None
    if prof:
        for n in PROFILED:
            if n == "model.forward":
                continue
            setattr(tdi, n, prof.wrap(n, getattr(tdi, n)))

    def model_for(ck, K=None):
        key = (str(ck), K)
        if key not in models:
            if K is None:
                m = tdi.GRITSCRFDiploidIndel.load_from_checkpoint(str(ck), map_location=dev, strict=False)
            else:
                sys.path.insert(0, str(W / "restrict-wt/experiments/big-panel/scripts"))
                import bigpanel_eval as bpe
                m = bpe.load_model(K, dev)
            m = m.eval().to(dev)
            if prof:
                m.forward = prof.wrap("model.forward", m.forward)
            models[key] = m
        return models[key]

    for case in a.cases:
        sl = slug(case)
        if a.skip_existing and (out / f"{sl}.json").exists():
            continue
        t_load = time.perf_counter()
        kind, spec = case.split(":", 1)
        own = None
        if kind == "maize":
            ds, ind, depth = spec.split(":")
            src = W / f"scratch/editmatch/model_eval_E/rows_{depth}/eval__{ds}__{ind}__{depth}x"
            data = np.load(src / "windowed_k25native_wcount.npy")
            row_bin = hae.row_bin_from_bins(src / "raw.npy.bins.tsv", data.shape[0], data.shape[1], bin_size=256)
            model = model_for(MAIZE_CK)
            K = int(model.num_parents)
            kw = dict(preset="placedfix_hetdel_hs_peel", route=True, knockout="homoroute", batch_size=256)
        elif kind == "k88":
            os.environ["RESTRICT_SCRATCH"] = str(W / "scratch/wholechrom_speed/k88_rows")
            sys.path.insert(0, str(W / "restrict-wt/experiments/restricted-decode/scripts"))
            import restrict_eval as re_
            assert re_.infer_real_founder_pairs is tdi.infer_real_founder_pairs or prof
            depth = spec.rsplit("__", 1)[1].rstrip("x")
            row = [x for x in re_.rows(depth, [spec])][0]
            data, names, row_bin, _bins, _sp, _cond = re_.load_row(row)
            K = len(names)
            model = model_for(None, K)
            kw = dict(preset="placedfix_hetdel_hs_peel", route=True, knockout="homoroute", batch_size=128,
                      route_disj_hybrid=re_.oracle_cut(row))
        elif kind == "grape":
            d = Path(spec)
            model = model_for(GRAPE_CK)
            K = int(model.num_parents)
            data = np.load(d / "windowed.npy")
            m = pd.read_csv(d / "map.tsv", sep="\t")
            n_real = np.load(d / "window_founders.npy").shape[1]
            if n_real < K:
                n = n_real; shp = data.shape[:2] + (K - n,)
                tern, lab, dist, cnt = data[..., :n], data[..., n:n + 2], data[..., n + 2:2 * n + 2], data[..., 2 * n + 2:]
                lab = np.where(lab >= n, K, lab).astype(data.dtype)
                data = np.concatenate([tern, np.zeros(shp, data.dtype), lab, dist, np.full(shp, -1, data.dtype), cnt,
                                       np.zeros(shp, data.dtype)], axis=2)
            cid = {cc: i for i, cc in enumerate(dict.fromkeys(m.contig))}
            row_bin = (m.bin.to_numpy(np.int64) * 256 + (m.contig.map(cid).to_numpy(np.int64) << 40)).reshape(data.shape[:2])
            own = (m.use.to_numpy() == 1).reshape(data.shape[:2])
            pr = dict(tdi.INFERENCE_PRESETS["placedfix_hetdel_hs_peel"]); pr.pop("peel")
            kw = dict(route=True, knockout="homoroute", batch_size=64, own=own, **pr)
        elif kind == "grapewgs":
            sys.path.insert(0, str(repo / "experiments/peel-wholechrom"))
            import eval_wgs_modes as ewm
            from python.crf import ropebwt_npy_to_matrix as n2m
            d = Path(spec)
            zc = np.load(d / "chroms.npz")
            blocks, meta, raw, b = ewm.windows_from_chroms(zc)
            data = ewm.encode(n2m, np.concatenate([raw[bl] for bl in blocks]).astype(np.int32))
            own = np.stack([mm[2] for mm in meta])
            cid = {cc: i for i, cc in enumerate(pd.unique([mm[0] for mm in meta]))}
            row_bin = np.stack([b[bl] for bl in blocks]).astype(np.int64) * ewm.BIN + \
                (np.array([cid[mm[0]] for mm in meta])[:, None] << 40)
            model = model_for(GRAPE_CK)
            K = int(model.num_parents)
            pr = dict(tdi.INFERENCE_PRESETS["placedfix_hetdel_hs_peel"]); pr.pop("peel")
            kw = dict(route=True, knockout="homoroute", batch_size=32, own=own, **pr)
        else:
            raise SystemExit(f"unknown case kind {kind}")
        t_load = time.perf_counter() - t_load
        runs = []
        for _ in range(a.repeat):
            if prof:
                prof.t.clear(); prof.n.clear()
            tm = {}
            if dev == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            cp = None
            if a.cprofile:
                import cProfile
                cp = cProfile.Profile(); cp.enable()
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                lo, hi = tdi.infer_real_founder_pairs(model, data, K, device=dev, row_bin=row_bin, timings=tm, **kw)
            if cp is not None:
                if dev == "cuda":
                    torch.cuda.synchronize()
                cp.disable()
                import pstats
                sio = io.StringIO()
                pstats.Stats(cp, stream=sio).sort_stats("cumulative").print_stats(40)
                (out / f"{sl}.cprof.txt").write_text(sio.getvalue())
            if dev == "cuda":
                torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            run = dict(seconds=round(sec, 3), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)
                       if dev == "cuda" else None, **{k: round(v, 3) for k, v in tm.items()})
            if prof:
                run["profile_s"] = {k: round(v, 3) for k, v in sorted(prof.t.items(), key=lambda x: -x[1])}
                run["profile_calls"] = dict(prof.n)
            runs.append(run)
        log = [l.strip() for l in buf.getvalue().splitlines() if any(x in l for x in ("route:", "peel:", "hap_switch:"))]
        own_m = np.ones(lo.shape, bool) if own is None else np.asarray(own, bool)
        np.savez_compressed(out / f"{sl}.npz", lo=lo.astype(np.int16), hi=hi.astype(np.int16), own=own_m)
        res = dict(case=case, repo=str(repo), commit=os.popen(f"git -C {repo} rev-parse --short HEAD").read().strip(),
                   K=K, windows=int(data.shape[0]), rows=int(own_m.sum()), load_s=round(t_load, 2), runs=runs, log=log,
                   gpu=torch.cuda.get_device_name() if dev == "cuda" else "cpu", set=a.set,
                   cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
        (out / f"{sl}.json").write_text(json.dumps(res, indent=1))
        print(f"{case}  {runs[-1]['seconds']} s  peak {runs[-1]['peak_gb']} GB  {log[:1]}", flush=True)


def compare(a):
    rows = []
    for f in sorted(Path(a.ref).glob("*.npz")):
        g = Path(a.new) / f.name
        if not g.exists():
            continue
        x, y = np.load(f), np.load(g)
        own = x["own"]
        diff = ((x["lo"] != y["lo"]) | (x["hi"] != y["hi"])) & own
        jr = json.loads(f.with_suffix(".json").read_text()); jn = json.loads(g.with_suffix(".json").read_text())
        rows.append(dict(case=jr["case"], rows=int(own.sum()), differing_rows=int(diff.sum()),
                         identical=bool(diff.sum() == 0), ref_s=jr["runs"][-1]["seconds"], new_s=jn["runs"][-1]["seconds"],
                         ref_peak_gb=jr["runs"][-1]["peak_gb"], new_peak_gb=jn["runs"][-1]["peak_gb"]))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if a.out:
        df.to_csv(a.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
