#!/usr/bin/env python
"""Tables for results/wholechrom_speed/RESULTS.md from wcs_bench.py outputs.

  wcs_tables.py REF_DIR NEW_DIR OUT_DIR
Writes equivalence.tsv (every case in both dirs: owned rows, differing rows, seconds, peak GPU GB) and
profile.tsv (per-stage seconds of every case, both arms) and prints markdown tables.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = [("encoder forward", ["model.forward"]), ("router", ["route_real_sample"]),
          ("sequence prep (CPU gather)", ["_wholechrom_sequences"]),
          ("factorised pair Viterbi (incl. backtrace)", ["hap_factor_pair_viterbi"]),
          ("homozygous Viterbi", ["hap_homo_viterbi"]),
          ("peel re-decodes (slice Viterbi)", ["hap_slice_viterbi"]),
          ("peel phasing + fixed track", ["phase_pair_path", "peel_fixed_track"]),
          ("backtraces (all passes)", ["_backtrace"])]


def short(case):
    return case.replace("/local/workdir/zrm22/HackathonJun2026/grits_workdir/", "").replace(
        "scratch/wholechrom_only/grape_e2e/", "")


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ref, new, out = map(Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    eq, pr = [], []
    for f in sorted(ref.glob("*.npz")):
        g = new / f.name
        if not g.exists():
            continue
        x, y = np.load(f), np.load(g)
        own = x["own"]
        d = ((x["lo"] != y["lo"]) | (x["hi"] != y["hi"])) & own
        jr, jn = (json.loads(p.with_suffix(".json").read_text()) for p in (f, g))
        rr, rn = jr["runs"][-1], jn["runs"][-1]
        eq.append(dict(case=short(jr["case"]), K=jr["K"], rows=int(own.sum()), differing_rows=int(d.sum()),
                       router=next((l for l in jr["log"] if l.startswith("route:")), ""),
                       peel=any(l.startswith("peel: hybrid") for l in jr["log"]),
                       ref_s=rr["seconds"], new_s=rn["seconds"], speedup=round(rr["seconds"] / rn["seconds"], 1),
                       ref_decode_s=rr.get("decode_s"), new_decode_s=rn.get("decode_s"),
                       ref_peak_gb=rr["peak_gb"], new_peak_gb=rn["peak_gb"], ref_commit=jr["commit"],
                       new_commit=jn["commit"]))
        for arm, r in (("ref", rr), ("new", rn)):
            p = r.get("profile_s", {})
            row = dict(case=short(jr["case"]), arm=arm, total_s=r["seconds"])
            for name, keys in STAGES:
                row[name] = round(sum(p.get(k, 0.0) for k in keys), 2)
            row["hap_decode_sequences"] = p.get("hap_decode_sequences")
            pr.append(row)
    eq, pr = pd.DataFrame(eq), pd.DataFrame(pr)
    eq.to_csv(out / "equivalence.tsv", sep="\t", index=False)
    pr.to_csv(out / "profile.tsv", sep="\t", index=False)
    print(md(eq.drop(columns=["ref_commit", "new_commit"])))
    print()
    print(md(pr))


if __name__ == "__main__":
    main()
