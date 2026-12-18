"""Collect the decode-mode comparison into one table (arm x dataset rows):
  make_results.py DECODE_MODES_DIR      (reads runs/<model>/..., writes results.tsv)
Columns (blank where a dataset has no such measure; all MEASURED from the runs):
  model, dataset, subset, arm, n, acc_name, acc_identical, changes_called, changes_true, found_1mb_pct,
  false_changes, agreement_pct, chance_pct, repeat_agreement_pct, seconds_per_item, peak_gpu_MB, note."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(sys.argv[1]); runs = R / "runs"
ARMS = ["win", "winpeel", "wc", "wcpeel"]
MODEL = {"v2wgs": "new model (amplicon + whole-genome)", "v1": "grape-trained model (amplicon only)"}
out = []


def add(**k):
    out.append(k)


def timing(root, prefix):
    t = root / "timing.tsv"
    if not t.exists():
        return {}
    x = pd.read_csv(t, sep="\t")
    x = x[x.tag.str.startswith(prefix)]
    return {a: (g.seconds.mean(), g.peak_alloc_MB.max()) for a, g in x.groupby("arm")}


for m in ("v2wgs", "v1"):
    amp = runs / m / "amplicon"
    if amp.exists():
        fam = amp / "score_simfam" / "scores_by_family.tsv"
        if fam.exists():
            x = pd.read_csv(fam, sep="\t")
            x = x[(x.samples == "all") & (x.stat == "mean")]
            tm = timing(amp, "simfam")
            for _, r in x.iterrows():
                add(model=MODEL[m], dataset=f"amplicon simulated family ({r.family})", subset="20 progeny", arm=r.set,
                    n=r.n, acc_name=r.hap_name, acc_identical=r.hap_ident, changes_called=r.called_per_chr,
                    changes_true=r.true_vis_per_chr, found_1mb_pct=r.found_1mb_pct, false_changes=r.false_changes,
                    seconds_per_item=tm.get(r.set, (np.nan,))[0], peak_gpu_MB=tm.get(r.set, (np.nan, np.nan))[1],
                    note="marker level; changes per chromosome (both parents); false = called changes >1 Mb from any true one (per sample)")
        tm = timing(amp, "inpanel")
        for a in ARMS:
            f = amp / a / "inpanel_scores.tsv"
            if f.exists():
                x = pd.read_csv(f, sep="\t")
                add(model=MODEL[m], dataset="amplicon simulated in-panel test individuals", subset="all 61 founders",
                    arm=a, n=len(x), acc_name=x.hap_acc.mean(), acc_identical=x.hap_ibd.mean(),
                    changes_called=x.sw_called.mean(), changes_true=x.sw_true.mean(),
                    seconds_per_item=tm.get(a, (np.nan,))[0], peak_gpu_MB=tm.get(a, (np.nan, np.nan))[1],
                    note="row level; changes per chromosome per parent")
        tm = timing(amp, "pilot1")
        for a in ARMS:
            d = amp / a / "pilot1"
            if not (d / "per_sample.tsv").exists():
                continue
            ps = pd.read_csv(d / "per_sample.tsv", sep="\t")
            ib = pd.read_csv(d / "ibd_rescore.tsv", sep="\t") if (d / "ibd_rescore.tsv").exists() else None
            rep = json.load(open(d / "replicates.json")) if (d / "replicates.json").exists() else {}
            log = (d / "phase_switch_check.log").read_text() if (d / "phase_switch_check.log").exists() else ""
            for mode in ("parents4", "all61"):
                x = ps[(ps.kind == "real") & (ps["mode"] == mode)]
                mm = re.search(rf"{a}_{mode}\s+all\s+libs\s+\d+: switches/chr/parent ([\d.]+) .*?excluding them ([\d.]+)", log)
                ra = [rep[k][3] for k in rep if k.startswith(f"{mode}|T20")]
                rb = rep.get(f"{mode}|unrel", [np.nan] * 3)
                ibx = ib[(ib.kind == "real") & (ib["mode"] == mode)] if ib is not None else pd.DataFrame()
                add(model=MODEL[m], dataset="real amplicon progeny F2-35 x DVIT2027 (32 libraries)",
                    subset={"parents4": "parents only (4 haplotypes)", "all61": "all 61 founders"}[mode], arm=a,
                    n=len(x), acc_name=ibx.cross_strict.median() if len(ibx) else np.nan,
                    acc_identical=ibx.cross_ibd.median() if len(ibx) else np.nan,
                    changes_called=float(mm.group(2)) if mm else np.nan, changes_true=0.74,
                    repeat_agreement_pct=np.mean(ra) if ra else np.nan, chance_pct=rb[2],
                    seconds_per_item=tm.get(a, (np.nan,))[0], peak_gpu_MB=tm.get(a, (np.nan, np.nan))[1],
                    note="no truth. acc = rows called as an F2-35 x DVIT2027 accession pair (median library; identical = "
                         "same amplicon sequence); changes = per chromosome per parent excluding mapped phase points "
                         "(median library), expected ~0.74; repeat = both parents agree between repeat wells (mean "
                         "of 2 pairs), chance = unrelated pairs")
                y = ps[(ps.kind == "sim") & (ps["mode"] == mode)]
                if len(y):
                    iy = ib[(ib.kind == "sim") & (ib["mode"] == mode) & (ib.rows >= 2000)] if ib is not None else pd.DataFrame()
                    add(model=MODEL[m], dataset="simulated F1s of the pilot cross (19)", subset=mode, arm=a, n=len(y),
                        acc_name=iy.hap_strict.mean() if len(iy) else y.hap_acc.mean(),
                        acc_identical=iy.hap_ibd.mean() if len(iy) else np.nan,
                        changes_called=((y.swa + y.swb) / 2).mean(), changes_true=y.true_sw.mean(),
                        note="changes per chromosome per parent (called: within the cross; true: label pair changes)")
    sc = []
    for a in ARMS:
        fs = list((runs / m / "wgs").glob(f"part*/{a}/scores.tsv"))
        if fs:
            x = pd.concat([pd.read_csv(f, sep="\t") for f in fs]); x["arm"] = a; sc.append(x)
    if sc:
        x = pd.concat(sc)
        common = set.intersection(*[set(g["sample"]) for _, g in x.groupby("arm")])
        x = x[x["sample"].isin(common)]                  # the same individuals in every arm
        x["bin"] = pd.cut(x.depth, [0, 0.3, 1.0, 10], labels=["0.1-0.3x", "0.3-1x", "1-4x"])
        x["panel"] = np.where(x.diverged.fillna("") != "", "diverged", "in-panel")
        for (a, b, p), g in x.groupby(["arm", "bin", "panel"], observed=True):
            add(model=MODEL[m], dataset="whole-genome simulated test individuals", subset=f"{b} {p}", arm=a, n=len(g),
                acc_name=100 * g.hap_acc.mean(), acc_identical=100 * g.hap_tie.mean(), changes_called=g.sw_called.mean(),
                changes_true=g.sw_true.mean(), seconds_per_item=g.seconds.mean(), peak_gpu_MB=g.peak_alloc_MB.max(),
                note="2 whole chromosomes per individual; identical = same read evidence; changes per chromosome per "
                     "parent; seconds per individual")
        for a, g in x.groupby("arm"):
            add(model=MODEL[m], dataset="whole-genome simulated test individuals", subset="all", arm=a, n=len(g),
                acc_name=100 * g.hap_acc.mean(), acc_identical=100 * g.hap_tie.mean(), changes_called=g.sw_called.mean(),
                changes_true=g.sw_true.mean(), seconds_per_item=g.seconds.mean(), peak_gpu_MB=g.peak_alloc_MB.max())
    sh = runs / m / "splithalf" / "results.tsv"
    if sh.exists():
        x = pd.read_csv(sh, sep="\t")
        tm = pd.read_csv(runs / m / "splithalf" / "timing.tsv", sep="\t") if (runs / m / "splithalf" / "timing.tsv").exists() else None
        for _, r in x.iterrows():
            t = tm[(tm.arm == r.arm) & tm.tag.str.endswith(f"_d{r.depth}")] if tm is not None else pd.DataFrame()
            add(model=MODEL[m], dataset="real deep vine F05 split halves (paired-aligned)", subset=f"{r.depth}x per half",
                arm=r.arm, n=2, changes_called=r.changes_per_chrom, agreement_pct=r.same_accession_pair_pct,
                chance_pct=r.chance_same_accession_pair_pct,
                seconds_per_item=t.seconds.mean() if len(t) else np.nan,
                peak_gpu_MB=t.peak_alloc_MB.max() if len(t) else np.nan,
                note="no truth. changes = founder-pair changes per chromosome (mean of halves); agreement = both halves "
                     "name the same accession pair on a 10 kb grid; chance = half B rotated")
cols = ["model", "dataset", "subset", "arm", "n", "acc_name", "acc_identical", "changes_called", "changes_true",
        "found_1mb_pct", "false_changes", "agreement_pct", "chance_pct", "repeat_agreement_pct", "seconds_per_item",
        "peak_gpu_MB", "note"]
D = pd.DataFrame(out).reindex(columns=cols)
D["arm"] = D.arm.map({"win": "window", "winpeel": "window + peel (current default)", "wc": "whole chromosome",
                      "wcpeel": "whole chromosome + peel"}).fillna(D.arm)
D.to_csv(R / "results.tsv", sep="\t", index=False, float_format="%.3f")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 30)
print(D.drop(columns="note").round(2).to_string(index=False))
