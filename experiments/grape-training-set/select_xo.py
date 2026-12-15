"""Selection table for the switching-constraint candidates (grape-v1 decode multipliers and constrained stage-2 re-fits).
  select_xo.py SPLIT TAG [TAG ...]        SPLIT = discovery (selection) | heldout (final report only)
Per tag: in-panel validation (model_eval/TAG/val_inpanel, 60 individuals, all 61 offered): mean per-haplotype accuracy,
identical-sequence (tie-aware) accuracy, called/true crossovers; real progeny of SPLIT (phase_split.tsv): parents-only
switches/chr/parent (median library) all and excluding the 42 mapped phase points (phase_switch_check.py), and all-61
one-of-each-parent by name (per_sample.tsv cross) and identical-sequence (ibd_rescore.tsv cross_ibd), medians.
Rule (discovery): hap_acc and tie_acc within 0.3 points of grape-v1, then excl-phase switches closest to 0.74."""
import re, subprocess, sys
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent
O = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/model_eval")
B2 = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/pilot1_batch2")
PY = "/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python"
split, tags = sys.argv[1], sys.argv[2:]
S = pd.read_csv(B2 / "phase_split.tsv", sep="\t")
libs = set(S[S.split == split].name)
rows = []
for t in tags:
    r = dict(model=t)
    v = O / t / "val_inpanel" / "scores.tsv"
    if v.exists():
        s = pd.read_csv(v, sep="\t")
        r.update(n_val=len(s), hap_acc=s.hap_acc.mean(), tie_acc=s.hap_ibd.mean(), xo_ratio=s.sw_called.mean() / s.sw_true.mean())
    p = O / t / "pilot1"
    out = subprocess.run([PY, str(H / "phase_switch_check.py"), f"{t}={p}/real/parents4"], capture_output=True, text=True).stdout
    m = re.search(rf"^{re.escape(t)}\s+{split}\s+libs\s+(\d+): switches/chr/parent ([\d.]+) .*?excluding them ([\d.]+)", out, re.M)
    if m:
        r.update(n_libs=int(m[1]), sw_all=float(m[2]), sw_excl_phase=float(m[3]))
    if not (p / "per_sample.tsv").exists():        # diag_decode.sh: parents-only discovery decodes only
        rows.append(r); continue
    ps = pd.read_csv(p / "per_sample.tsv", sep="\t"); ps = ps[(ps.kind == "real") & ps.name.isin(libs)]
    ib = pd.read_csv(p / "ibd_rescore.tsv", sep="\t"); ib = ib[(ib.kind == "real") & ib.name.isin(libs)]
    a = ps[ps["mode"] == "all61"]
    r.update(n_all61=len(a), by_name=a.cross.median(), identical_seq=ib[ib["mode"] == "all61"].cross_ibd.median(),
             sw_F235_p4=ps[ps["mode"] == "parents4"].swa.median(), sw_DVIT_p4=ps[ps["mode"] == "parents4"].swb.median())
    rows.append(r)
d = pd.DataFrame(rows)
if split == "discovery" and "grape-v1" in set(d.model):
    ref = d[d.model == "grape-v1"].iloc[0]
    d["ok"] = (d.hap_acc >= ref.hap_acc - 0.3) & (d.tie_acc >= ref.tie_acc - 0.3)
    d["dev_0.74"] = (d.sw_excl_phase - 0.74).abs()
    ok = d[d.ok]
    d["selected"] = d.model == (ok.sort_values("dev_0.74").iloc[0].model if len(ok) else None)
print(d.round(3).to_string(index=False))
