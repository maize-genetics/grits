"""manifest.tsv for the grape training set: specs + per-individual simulation and matrix statistics + windows +
hidden accession (out-of-panel variant).   write_manifest.py OUT_DIR"""
import json, sys
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1])
s = pd.read_csv(out / "specs.tsv", sep="\t")
rows = []
for name in s["sample"]:
    d = out / "individuals" / name
    st = json.load(open(d / "stats.json")); sj = json.load(open(d / "sim.json"))
    r = {k: st[k] for k in ["rows", "reads", "occ_bins", "rows_per_bin", "match", "deletion", "med_match", "le2", "no_parent",
                            "no_label_match", "offtarget_bins", "input_reads", "st_FILTERED", "ev0", "ev1", "ev_gt1",
                            "rows_without_clean_read"]}
    r.update(sample=name, crossovers=sj["crossovers"], segments=sj["segments"], profile_name=sj["profile_name"],
             simulated_reads=sj["n_reads"])
    rows.append(r)
m = s.merge(pd.DataFrame(rows), on="sample")
for v in ["inpanel", "heldout30"]:
    w = pd.concat([pd.read_csv(out / "arrays" / f"grape_rhampseq_{v}_{sp}.individuals.tsv", sep="\t")[["sample", "windows"]]
                   for sp in ["train", "validation", "test"]])
    m = m.merge(w.rename(columns={"windows": "windows_" + v}), on="sample")
h = pd.read_csv(out / "heldout_plan.tsv", sep="\t")[["sample", "hidden", "label_cells_relabelled", "label_cells", "rows_dropped", "reads_dropped"]]
m = m.merge(h.rename(columns={"hidden": "heldout30_hidden_accession", "label_cells_relabelled": "heldout30_label_cells_relabelled",
                              "label_cells": "heldout30_label_cells", "rows_dropped": "heldout30_rows_dropped",
                              "reads_dropped": "heldout30_reads_dropped"}), on="sample", how="left")
m.insert(1, "data_type", "rhampseq")
m.to_csv(out / "manifest.tsv", sep="\t", index=False, float_format="%.5g")
print(f"manifest: {len(m)} individuals, {m.shape[1]} columns")
