#!/usr/bin/env bash
# Stage D after generation: inds list, in-panel arrays, out-of-panel variant, manifest. 16 workers.
set -euo pipefail
OUT=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_full
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape-wt/experiments/grape-training-set
export LD_LIBRARY_PATH=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/lib
P=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python
cd $OUT
n_done=$(ls individuals/*/DONE | wc -l); echo "done markers: $n_done"
[ "$n_done" -eq 5500 ] || { echo "not all individuals done"; exit 1; }
$P - <<'PY'
import pandas as pd
s = pd.read_csv("specs.tsv", sep="\t")
s["dir"] = "/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_full/individuals/" + s["sample"]
s[["sample", "dir", "split"]].to_csv("tmp/inds.tsv", sep="\t", index=False)
PY
[ -f template_identity.npy ] || $P $W/template_identity.py template_identity.npy --workers 16
$P $W/hide_accession.py --specs specs.tsv --inds-dir individuals --identity template_identity.npy --out heldout_plan.tsv --frac 0.3 --workers 16
for split in train validation test; do
  $P $W/build_arrays.py --inds tmp/inds.tsv --split $split --out arrays --workers 16 --prefix grape_rhampseq
  $P $W/build_arrays.py --inds tmp/inds.tsv --split $split --out arrays --workers 16 --variant heldout30 --prefix grape_rhampseq
done
$P $W/write_manifest.py $OUT
echo finalize done
