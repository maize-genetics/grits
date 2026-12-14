#!/usr/bin/env bash
# Stage D after generation: inds list, out-of-panel plan, in-panel + heldout30 arrays per split, manifest.
# Resumable: each step writes arrays/.done_<step> when it completes and is skipped on a re-run; a step that was
# interrupted is simply redone from scratch (it overwrites its own outputs). Delete a marker to force a step.
set -euo pipefail
OUT=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_full
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape-wt/experiments/grape-training-set
export LD_LIBRARY_PATH=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/lib
P=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python
cd $OUT; mkdir -p arrays
step() { local name=$1; shift; if [ -e arrays/.done_$name ]; then echo "skip $name"; else echo "$(date +%T) start $name"; "$@"; touch arrays/.done_$name; echo "$(date +%T) done $name"; fi; }
n_done=$(ls individuals/*/DONE | wc -l); echo "done markers: $n_done"
[ "$n_done" -eq 5500 ] || { echo "not all individuals done"; exit 1; }
$P - <<'PY'
import pandas as pd
s = pd.read_csv("specs.tsv", sep="\t")
s["dir"] = "/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_full/individuals/" + s["sample"]
s[["sample", "dir", "split"]].to_csv("individuals.tsv", sep="\t", index=False)
PY
[ -f template_identity.npy ] || $P $W/template_identity.py template_identity.npy --workers 16
step heldout_plan $P $W/hide_accession.py --specs specs.tsv --inds-dir individuals --identity template_identity.npy --out heldout_plan.tsv --frac 0.3 --workers 16
for split in train validation test; do
  step inpanel_$split $P $W/build_arrays.py --inds individuals.tsv --split $split --out arrays --workers 16 --prefix grape_rhampseq
  step heldout30_$split $P $W/build_arrays.py --inds individuals.tsv --split $split --out arrays --workers 16 --variant heldout30 --prefix grape_rhampseq
done
step manifest $P $W/write_manifest.py $OUT
echo finalize done
