#!/usr/bin/env python
"""Whole-chromosome-only validation: decode real NAM GBS lanes or 88-founder simulated rows with one GRITS checkout.

  wo_decode.py nam  --repo REPO --arm NAME --preset P --lanes nam_rows.tsv --out OUTROOT [--device cuda]
  wo_decode.py k88  --repo REPO --arm NAME --preset P --depth 0.1 --out OUTROOT [--keys ...] [--batch 128]

The checkout's own default decode is used (no decode= argument): on local/peel-wholechrom (f0662cb) that is the
per-window decode (the OLD default), on local/wholechrom-only the whole-chromosome decode (the only one).
nam: the grits-run-sample decode (route=True, knockout homoroute, BED per chromosome by output_collapse_bed) of each
     lane's core50 alignment -> OUTROOT/<lane>/<arm>/{bed/, meta.json}.
k88: restricted-decode's lo88 rows (leave-own-out 88-founder panel, ORACLE route = true hybrid / non-hybrid call),
     BEDs as restrict_eval.write_bed -> OUTROOT/dec/<arm>_<depth>/<key>/ (scored by restrict_score.py).
meta.json records wall seconds and peak GPU memory of the infer_real_founder_pairs call.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir")
NEW = W / "wholechrom-only-wt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["nam", "k88"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes")
    ap.add_argument("--depth")
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--lattice", action="store_true", help="full pair lattice instead of the factorised decode (checks)")
    a = ap.parse_args()
    repo = Path(a.repo)
    sys.path[:0] = [str(repo / "src"), str(repo)]
    import torch
    import python.crf.train_diploid_indel as tdi                 # the chosen checkout's module, imported first
    from python.crf.train_diploid_indel import GRITSCRFDiploidIndel, infer_real_founder_pairs
    print(f"code: {tdi.__file__}", flush=True)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)

    def run(model, data, K, row_bin, **kw):
        if dev == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            lo, hi = infer_real_founder_pairs(model, data, K, device=dev, batch_size=a.batch, preset=a.preset,
                                              route=True, row_bin=row_bin, knockout="homoroute",
                                              **({"hap_decode": "lattice"} if a.lattice else {}), **kw)
        if dev == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        pk = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None
        log = [l.strip() for l in buf.getvalue().splitlines()
               if any(x in l for x in ("route:", "hap_switch:", "peel:", "homoroute:"))]
        return lo, hi, dict(seconds=round(sec, 2), gpu_peak_gb=None if pk is None else round(pk, 2), log=log,
                            code=str(tdi.__file__), preset=a.preset, arm=a.arm)

    if a.mode == "nam":
        sys.path.insert(0, str(NEW / ".claude/skills/grits-run-sample/scripts"))
        import decode_sample as ds
        from src.python.bed_io.bed import output_collapse_bed
        model = GRITSCRFDiploidIndel.load_from_checkpoint(os.environ["CK"], map_location=dev, strict=False).eval().to(dev)
        K = int(model.num_parents)
        lanes = pd.read_csv(a.lanes, sep="\t")
        for r in lanes.itertuples():
            lane = f"{r.ril}_{r.unit}"
            od = out / lane / a.arm
            if (od / "meta.json").exists():
                continue
            d = Path(r.input)
            data = np.load(d / "windowed_k25native_wcount.npy")
            names = pd.read_csv(d / "raw.npy.gametes.tsv", sep="\t").sort_values("gameteIndex")["sampleName"].tolist()
            layout = ds.contig_layout(d / "raw.npy.bins.tsv")
            rb = np.concatenate([np.asarray(p, np.int64) + (ci << 40) for ci, (_, p, _) in enumerate(layout)])
            rb = rb.reshape(data.shape[:2])
            lo, hi, meta = run(model, data, K, rb)
            (od / "bed").mkdir(parents=True, exist_ok=True)
            lo, hi = lo.reshape(-1), hi.reshape(-1)
            cur = 0
            het = []
            for contig, pos, n in layout:
                m = n * ds.WINDOW
                p1, p2 = lo[cur:cur + m].astype(int), hi[cur:cur + m].astype(int)
                cur += m
                keep = (p1 < len(names)) & (p2 < len(names))
                if not keep.any():
                    continue
                rows = pd.DataFrame({"chrom": contig, "start": pos[keep], "end": pos[keep] + 1,
                                     "parent1": [names[i] for i in p1[keep]], "parent2": [names[i] for i in p2[keep]],
                                     "row": np.flatnonzero(keep)})
                output_collapse_bed(rows, str(od / "bed" / f"{lane}_{contig}_imputed.bed"), fill_switch_gaps=True)
                het.append(float((rows.parent1 != rows.parent2).mean()))
            meta.update(lane=lane, windows=int(data.shape[0]), het=float(np.mean(het)) if het else None,
                        hybrid_used=any("hybrid=True" in l for l in meta["log"] if l.startswith("route:")))
            (od / "meta.json").write_text(json.dumps(meta, indent=1))
            print(lane, a.arm, meta["seconds"], "s", meta["log"][:1], flush=True)
    else:
        os.environ["RESTRICT_SCRATCH"] = str(out)
        sys.path.insert(0, str(W / "restrict-wt/experiments/restricted-decode/scripts"))
        import restrict_eval as re_                              # reuses our already-imported GRITS module
        assert re_.infer_real_founder_pairs is infer_real_founder_pairs
        re_.B = out
        models = {}
        for r in re_.rows(a.depth, a.keys):
            tag = f"{a.arm}_{a.depth}"
            if (out / "dec" / tag / r["key"] / "meta.json").exists():
                continue
            data, names, row_bin, bins, _spans, cond = re_.load_row(r)
            K = len(names)
            if K not in models:
                models[K] = re_.bpe.load_model(K, dev)
            lo, hi, meta = run(models[K], data, K, row_bin, route_disj_hybrid=re_.oracle_cut(r))
            meta.update(row_key=r["key"], depth=a.depth, k=K, dataset=r["dataset_id"], individual=r["individual"],
                        kind=r["kind"], parents=re_.bpe.parents(r), cond=cond, founders=names, route_mode="oracle",
                        windows=int(data.shape[0]))
            re_.write_bed(tag, r, names, bins, lo, hi, meta)
            print(r["key"], a.arm, meta["seconds"], "s", f"{meta['gpu_peak_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
