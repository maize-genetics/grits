#!/usr/bin/env python
"""K=88 factorised-vs-full-lattice exactness check on whole chromosomes: for each given lo88 row (oracle route), the
windows of ONE chromosome (--contig, default the last) are decoded twice in the same process -- default factorised
decode and hap_decode="lattice" -- with the preset (peel included for hybrids) and the rows compared.
A whole-genome K=88 lattice decode of a hybrid takes hours on a shared GPU; one chromosome is the same decode.
  wo_k88_latcheck.py --depth 0.1 --keys KEY... [--contig -1] --out results/wholechrom_only/k88_latcheck.tsv"""
import argparse, contextlib, io, os, sys, time
from pathlib import Path
import numpy as np
W = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir")
NEW = W / "wholechrom-only-wt"
sys.path[:0] = [str(NEW / "src"), str(NEW)]
import torch  # noqa: E402
from python.crf.train_diploid_indel import infer_real_founder_pairs  # noqa: E402
sys.path.insert(0, str(W / "restrict-wt/experiments/restricted-decode/scripts"))
import restrict_eval as re_  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--depth", default="0.1"); ap.add_argument("--keys", nargs="+"); ap.add_argument("--contig", type=int, default=-1)
ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=64)
a = ap.parse_args()
re_.B = W / "scratch/wholechrom_only/k88"
dev = "cuda"
out = []
for r in re_.rows(a.depth, a.keys):
    data, names, row_bin, _b, _s, _c = re_.load_row(r)
    K = len(names)
    model = re_.bpe.load_model(K, dev)
    ctg = row_bin[:, 0] >> 40
    cid = np.unique(ctg)[a.contig]
    sel = ctg == cid
    d, rb = np.ascontiguousarray(data[sel]), row_bin[sel] - (cid << 40)
    res = {}
    for name, hd in (("factor", None), ("lattice", "lattice")):
        torch.cuda.synchronize(); t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            res[name] = infer_real_founder_pairs(model, d, K, device=dev, batch_size=a.batch,
                                                 preset="placedfix_hetdel_hs_peel", route=True, row_bin=rb,
                                                 knockout="homoroute", route_disj_hybrid=re_.oracle_cut(r), hap_decode=hd)
        torch.cuda.synchronize(); res[name + "_s"] = time.time() - t0
    diff = int(((res["factor"][0] != res["lattice"][0]) | (res["factor"][1] != res["lattice"][1])).sum())
    peel = [l.strip() for l in buf.getvalue().splitlines() if "peel:" in l]
    out.append(f"{r['key']}\tK={K}\tcontig={int(cid)}\trows={d.shape[0] * d.shape[1]}\tdiffering_rows={diff}\t"
               f"factor_s={res['factor_s']:.0f}\tlattice_s={res['lattice_s']:.0f}\t{peel[:1]}")
    print(out[-1], flush=True)
    del model; torch.cuda.empty_cache()
Path(a.out).write_text("\n".join(out) + "\n")
