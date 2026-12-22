#!/usr/bin/env python
"""
Minutes-scale OUT/IDX 0.1x genotype eval of a checkpoint: reuses each row's
existing model input (windowed_k25native_wcount.npy + raw.npy.bins.tsv +
raw.npy.gametes.tsv -- produced by read alignment, independent of the
checkpoint), runs the canonical infer_real_founder_pairs once per row with
the model loaded once, writes the BED with the pipeline's own
hae.write_imputed_bed, and scores it with fast_snprc_score (validated
identical to the full bed-to-vcf + compare path).

Results: results/<tag>_<scope>_fast/<tag>__<DS>__<IND>__0.1x.json and a
per-class summary printed at the end.
"""
import os
import argparse
import contextlib
import csv
import glob
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))
import simval_eval_indel as sei  # noqa: E402
# The model code must be imported BEFORE fast_snprc_score: the comparator it
# wraps puts another checkout's src/ first on sys.path, and whichever
# `python` package is imported first wins for the whole process.
sys.path.insert(0, sei.CRF_SRC)
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, infer_real_founder_pairs  # noqa: E402
import fast_snprc_score as fss  # noqa: E402
import heldout_assembly_eval as hae  # noqa: E402

WORK = Path(os.environ.get("GRITS_WORKDIR", "/nonexistent-GRITS_WORKDIR-unset"))
MANIFEST = "/workdir/shared_files/grits_crf_evaluation/reads/maize/simulated_validation/manifest.tsv"
SCOPES = {"out": ["OUT-INBRED", "OUT-HYB", "OUT-RIL2"],
          "idx": ["IDX-INBRED", "IDX-HYB", "IDX-RIL2"],
          "mix": ["MIX-HYB", "MIX-RIL", "MIX-RIL2"]}


def source_dir(ds, ind, DEPTH, input_glob="scratch/*_snprc"):
    """Any existing row dir for this sample with a complete model input."""
    for d in sorted(glob.glob(str(WORK / f"{input_glob}/*__{ds}__{ind}__{DEPTH}x"))):
        d = Path(d)
        if all((d / f).exists() for f in ("windowed_k25native_wcount.npy",
                                           "raw.npy.bins.tsv", "raw.npy.gametes.tsv")):
            return d
    raise FileNotFoundError(f"no existing model input for {ds} {ind} {DEPTH}x")


_PANEL = None


def _score(bed_dir, t1, t2):
    f1, f2 = fss.pair_from_bed(_PANEL, Path(bed_dir))
    return fss.score_arrays(_PANEL, fss.load_truth(t1), fss.load_truth(t2), f1, f2)


def _same_dir(a, b):
    """True if directories a and b hold the same file names with byte-identical contents."""
    a, b = Path(a), Path(b)
    if not b.is_dir():
        return False
    fa, fb = sorted(p.name for p in a.iterdir()), sorted(p.name for p in b.iterdir())
    return fa == fb and all((a / n).read_bytes() == (b / n).read_bytes() for n in fa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scope", nargs="+", choices=sorted(SCOPES), default=["out", "idx"])
    ap.add_argument("--oracle-homo", action="store_true",
                    help="force the true inbred/hybrid homo_scale (diagnostic)")
    ap.add_argument("--switch-scale", type=float, default=None,
                    help="scale the decoder's transition score (diagnostic; unset = 1.0, "
                         "or the router's choice with --route)")
    ap.add_argument("--decode", default="wholechrom",
                    help="wholechrom (the only decode: one path per contig over all its windows). Per-window "
                         "decoding (viterbi / marginal) was removed on purpose: CLAUDE.md, 'Decoding invariant: "
                         "whole chromosome only'")
    ap.add_argument("--het-scale", choices=["global", "chrom", "region"], default=None,
                    help="supervised-heads models: once-per-segment het prior from the pooled het head "
                         "(sample / chromosome / +-het-region windows); default: no het prior change")
    ap.add_argument("--het-region", type=int, default=5)
    ap.add_argument("--knockout", default=None,
                    help="diagnostic: decode with supervised-head outputs neutralised, comma-separated from "
                         "gate1, gatemean, xoconst, ood0")
    ap.add_argument("--aff-region", type=int, default=0,
                    help="supervised-heads models: regional affinity prior, +-N windows on the same "
                         "contig (needs --route for the window positions); 0 = genome-wide (default); -1 = each "
                         "window's own head output, no pooling")
    ap.add_argument("--depth-knobs", default=None,
                    help="train_diploid_indel.DEPTH_KNOBS key (e.g. v1): depth-aware read table + affinity "
                         "prior (supervised-heads models; needs --route for row_bin)")
    ap.add_argument("--preset", default=None,
                    help="train_diploid_indel.INFERENCE_PRESETS key (e.g. placedfix_hetdel; needs --route)")
    ap.add_argument("--hap-switch", type=json.loads, default=None,
                    help='per-haplotype switch pricing for router-hybrid samples, JSON, e.g. \'{"one": 0.5, "two": 1}\' '
                         '(infer_real_founder_pairs hap_switch; needs --route)')
    ap.add_argument("--peel", type=json.loads, default=None,
                    help='JSON, e.g. {"beta":0.5,"gamma":1,"iters":1} (infer_real_founder_pairs peel; needs --route)')
    ap.add_argument("--hap-decode", default=None,
                    help='pair decoder: unset = factorised (default, identical calls), "lattice" = full pair lattice '
                         '(checks), or JSON {"mode":"factor"}')
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="only these dataset classes (e.g. OUT-HYB IDX-HYB); default: every class of the scope")
    ap.add_argument("--reuse-identical", default=None,
                    help="reference TAG: a row whose BEDs are byte-identical to that tag's is not re-scored; its "
                         "result JSON is copied (with identical_to=TAG)")
    ap.add_argument("--score-workers", type=int, default=0,
                    help="score rows in N forked CPU workers while the next row decodes (0 = inline)")
    ap.add_argument("--skip-existing", action="store_true", help="skip rows whose result JSON already exists")
    ap.add_argument("--depth", default="0.1")
    ap.add_argument("--manifest", default=MANIFEST,
                    help="read-set manifest (default: the evaluation corpus; pass the calibration "
                         "corpus manifest to score calibration rows)")
    ap.add_argument("--input-glob", default="scratch/*_snprc",
                    help="row dirs holding the aligned model input, relative to WORK "
                         "(e.g. scratch/lift_s200_local20k for the -s 200 + adaptive alignment)")
    ap.add_argument("--route", action="store_true",
                    help="pick homo_scale and switch_scale per sample with route_real_sample")
    args = ap.parse_args()
    if args.decode != "wholechrom":
        from python.crf.train_diploid_indel import per_window_removed
        sys.exit(f"fast_eval_ckpt.py: {per_window_removed(f'--decode {args.decode}')}")
    if args.hap_decode not in (None, "lattice", "factor"):
        args.hap_decode = json.loads(args.hap_decode)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GRITSCRFDiploidIndel.load_from_checkpoint(
        args.ckpt, map_location=device, strict=False).eval().to(device)
    panel = fss.Panel()
    DEPTH = args.depth
    rows = [r for r in csv.DictReader(open(args.manifest), delimiter="\t") if r["coverage"] == DEPTH]

    summary = {}
    pool, pending = None, []
    if args.score_workers > 0:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        global _PANEL
        _PANEL = panel                       # inherited by the forked workers (copy-on-write)
        pool = ProcessPoolExecutor(args.score_workers, mp_context=mp.get_context("fork"))

    def finish(res, res_dir, key, ds):
        (res_dir / f"{key}.json").write_text(json.dumps(res, indent=1))
        summary.setdefault(ds, []).append(res["error_rate"])
        print(f"{key:<55} err={100 * res['error_rate']:6.2f}%  snprc={100 * res['snprc_error_rate']:6.2f}%  "
              f"{'(= ' + res['identical_to'] + ') ' if res.get('identical_to') else ''}"
              f"{res['homo_scale_log'] or ''}  ({res['wall_seconds']}s)", flush=True)

    def drain(block):
        for item in list(pending):
            fut, meta = item
            if block or fut.done():
                res = fut.result()
                res.update(meta[3])
                finish(res, *meta[:3])
                pending.remove(item)

    for scope in args.scope:
        out_root = WORK / "scratch" / f"{args.tag}_{scope}_fast"
        res_dir = WORK / "results" / f"{args.tag}_{scope}_fast"
        res_dir.mkdir(parents=True, exist_ok=True)
        for r in rows:
            ds, ind = r["dataset_id"], r["individual"]
            if ds not in SCOPES[scope] or (args.datasets and ds not in args.datasets):
                continue
            t0 = time.time()
            try:
                src = source_dir(ds, ind, DEPTH, args.input_glob)
            except FileNotFoundError as e:
                print(f"SKIP {e}", flush=True)
                continue
            key = f"{args.tag}__{ds}__{ind}__{DEPTH}x"
            if args.skip_existing and (res_dir / f"{key}.json").exists():
                continue
            data = np.load(src / "windowed_k25native_wcount.npy")
            # oracle kind: MIX-RIL keeps heterozygous stretches, so it has no single true call
            hs = ((1.0 if ds.endswith("-HYB") else None if ds.endswith("-RIL") else 0.0)
                  if args.oracle_homo else None)
            row_bin = hae.row_bin_from_bins(src / "raw.npy.bins.tsv", data.shape[0], data.shape[1], bin_size=256)
            timings = {}
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                pred_lo, pred_hi = infer_real_founder_pairs(model, data, sei.K, device=device,
                                                            homo_scale=hs, preset=args.preset,
                                                            switch_scale=args.switch_scale,
                                                            route=args.route, row_bin=row_bin,
                                                            decode=args.decode,
                                                            aff_region=args.aff_region,
                                                            het_scale=args.het_scale, het_region=args.het_region,
                                                            knockout=args.knockout,
                                                            depth_knobs=args.depth_knobs,
                                                            hap_switch=args.hap_switch, peel=args.peel,
                                                            hap_decode=args.hap_decode, timings=timings)
                bed_dir = out_root / key / "bed"
                hae.write_imputed_bed(ind, pred_lo, pred_hi, None,
                                      hae.load_gamete_names(src / "raw.npy.gametes.tsv"),
                                      src / "raw.npy.bins.tsv", bed_dir, bin_size=256)
            chosen = [l for l in buf.getvalue().splitlines()
                      if "homo_scale=" in l or "route:" in l or "hap_switch:" in l or "peel:" in l]
            meta = dict(row_key=key, status="ok", source_input=str(src),
                        homo_scale_log=" | ".join(c.strip() for c in chosen) if chosen else None,
                        wall_seconds=round(time.time() - t0, 1))
            if timings:
                meta["decode_timings"] = {k: round(v, 3) for k, v in timings.items()}
            if args.reuse_identical:
                rt = args.reuse_identical
                rkey = f"{rt}__{ds}__{ind}__{DEPTH}x"
                rbed = WORK / "scratch" / f"{rt}_{scope}_fast" / rkey / "bed"
                rjson = WORK / "results" / f"{rt}_{scope}_fast" / f"{rkey}.json"
                if rjson.exists() and _same_dir(bed_dir, rbed):
                    res = json.loads(rjson.read_text())
                    res.update(meta, identical_to=rt)
                    finish(res, res_dir, key, ds)
                    continue
            if pool is not None:
                fut = pool.submit(_score, str(bed_dir), r["truth_h1"], r["truth_h2"])
                pending.append((fut, (res_dir, key, ds, meta)))
                drain(False)
                continue
            f1, f2 = fss.pair_from_bed(panel, bed_dir)
            res = fss.score_arrays(panel, fss.load_truth(r["truth_h1"]),
                                   fss.load_truth(r["truth_h2"]), f1, f2)
            res.update(meta)
            finish(res, res_dir, key, ds)
    if pool is not None:
        drain(True)
        pool.shutdown()
    print()
    for ds, errs in summary.items():
        print(f"{ds:<12} n={len(errs)}  mean_error_rate={100 * np.mean(errs):.2f}%")


if __name__ == "__main__":
    main()
