"""Score the amplicon decodes of decode_modes.py for one model, every arm, with the existing scorers unchanged:
  score_amplicon.py ROOT [--arms win,winpeel,wc,wcpeel]
ROOT/<arm>/ holds simfam/<family>/simNNNNN, inpanel/all/gNNNNN and pilot1/<kind>/<mode>/<name> decodes.
  simfam   score_simulated_sets.py (copy of the family scorer, scoring unchanged) -> ROOT/score_simfam/
  inpanel  eval_k61.score (experiments/grape-training-set) -> ROOT/<arm>/inpanel_scores.tsv
  pilot1   pilot1_analyze.py + pilot1_ibd_rescore.py (run in ROOT/<arm>/pilot1) and phase_switch_check.py
Mirror-copy consistency (repeat_exact, pilot1 'rep') is meaningless for the whole-chromosome arms: rows a window does
not own (the mirror copies) are not decoded there."""
import argparse, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
TS = HERE.parent / "grape-training-set"
GRAPE = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape")
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--arms", default="win,winpeel,wc,wcpeel")
ap.add_argument("--parts", default="simfam,inpanel,pilot1")
a = ap.parse_args()
root = Path(a.root); arms = a.arms.split(","); parts = a.parts.split(",")

if "simfam" in parts:
    o = root / "score_simfam"; o.mkdir(exist_ok=True)
    r = subprocess.run([PY, "-I", str(HERE / "score_simulated_sets.py"), str(o)] +
                       [f"{arm}={root / arm / 'simfam'}" for arm in arms], capture_output=True, text=True)
    (o / "score.log").write_text(r.stdout + r.stderr)
    print("simfam rc", r.returncode, flush=True)

if "inpanel" in parts:
    sys.path.insert(0, str(TS))
    import eval_k61
    eval_k61.TID = np.load(GRAPE / "training_full/template_identity.npy").astype(np.float32)
    inds = [Path(l.strip()).name for l in open(GRAPE / "model_eval/test_inpanel100.txt") if l.strip()]
    for arm in arms:
        res = []
        for g in inds:
            d = root / arm / "inpanel" / "all" / g
            if (d / "calls.tsv").exists():
                res.append(eval_k61.score(GRAPE / "model_eval/unpacked_inpanel" / g / "map", d, "all"))
        pd.DataFrame(res).to_csv(root / arm / "inpanel_scores.tsv", sep="\t", index=False, float_format="%.3f")
        print("inpanel", arm, len(res), flush=True)

if "pilot1" in parts:
    S = pd.read_csv(GRAPE / "pilot1_batch2/samples.tsv", sep="\t", header=None, names=["kind", "name", "src"])
    S["src"] = [str((GRAPE / "pilot1_batch2" / s).resolve()) for s in S.src]
    for arm in arms:
        d = root / arm / "pilot1"
        S.to_csv(d / "samples.tsv", sep="\t", header=False, index=False)
        for s in ("pilot1_analyze.py", "pilot1_ibd_rescore.py"):
            r = subprocess.run([PY, str(TS / s), "all61"], cwd=d, capture_output=True, text=True)
            (d / (s[:-3] + ".log")).write_text(r.stdout + r.stderr)
        r = subprocess.run([PY, str(TS / "phase_switch_check.py"), f"{arm}_parents4={d / 'real' / 'parents4'}",
                            f"{arm}_all61={d / 'real' / 'all61'}"], capture_output=True, text=True)
        (d / "phase_switch_check.log").write_text(r.stdout + r.stderr)
        print("pilot1", arm, "done", flush=True)
