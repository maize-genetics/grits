"""Validation and per-sample tables for the crossover confidence scores (crossover_scores.py output).

  crossover_analysis.py OUT_ROOT
Reads OUT_ROOT/all/{changes_all.tsv.gz, true_changes.tsv, samples.tsv, missed_and_control_gaps.tsv}; writes
OUT_ROOT/validation/*.tsv, OUT_ROOT/real_progeny/*.tsv and OUT_ROOT/tables/<set>/<cohort>/<sample>.changes.tsv.

Simulated split: samples sim00001-sim00010 = fit half, sim00011-sim00020 = test half, in BOTH families (the families share
progeny genomes, so the split is by sample id). Combined score = logistic regression per model on the fit half.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from crossover_scores import match_greedy, acc  # noqa: E402

OUT = Path(sys.argv[1])
D = pd.read_csv(OUT / "all/changes_all.tsv.gz", sep="\t")
TR = pd.read_csv(OUT / "all/true_changes.tsv", sep="\t")
INFO = pd.read_csv(OUT / "all/samples.tsv", sep="\t")
MISS = pd.read_csv(OUT / "all/missed_and_control_gaps.tsv", sep="\t")
V = OUT / "validation"; V.mkdir(exist_ok=True)
R = OUT / "real_progeny"; R.mkdir(exist_ok=True)
NCHR = 19
SIM = ["grape_all61", "grape_parents", "maize_best25", "maize_parents"]
REAL = {"grape_parents4": "grape_parents", "maize_parents4": "maize_parents"}
LABEL = {"grape_all61": "grape model, all 61 haplotypes", "grape_parents": "grape model, parents only",
         "maize_best25": "maize model, best 25", "maize_parents": "maize model, parents only",
         "grape_parents4": "grape model, parents only", "maize_parents4": "maize model, parents only"}
SIM = [s for s in SIM if s in set(D.set)]
REAL = {k: v for k, v in REAL.items() if k in set(D.set) and v in SIM}
FAMS = {"test_F235xDVIT2027xY52212315_F2": "Y52212315", "test_F235xDVIT2027xHP1_F2": "HP1"}

slog = lambda x: np.sign(x) * np.log1p(np.abs(x))
lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
D["post_min"] = np.minimum(D.post_left, D.post_right)
D["read_llr_slog"] = slog(D.read_llr)
D["seg_llr_slog"] = slog(D.seg_llr)
SCORES = {  # name: (column, description)
    "p_lost_flank": "model posterior: called founder present then lost within +-4 rows",
    "p_lost_step": "model posterior: present then lost between the two rows",
    "p_change_flank": "model posterior: founder does not continue over +-4 rows",
    "p_change_step": "model posterior: founder does not continue between the two rows",
    "post_min": "model posterior of the called pair, lower of the two sides",
    "exp_changes_flank": "model posterior expected pair changes over +-4 rows",
    "read_llr": "reads: log-likelihood ratio change vs no change, 3 loci each side (min of sides)",
    "seg_llr": "reads: same over the whole adjacent segments",
    "flank_informative_reads": "reads distinguishing the changed haplotypes, 3 loci each side",
    "short_seg_markers": "markers in the shorter adjacent segment",
    "short_seg_bp": "bp of the shorter adjacent segment",
    "short_seg_informative_reads": "informative reads in the shorter adjacent segment",
    "recur_share": "share of other samples with a change of the same kind within 3 markers",
}
# parents-only sets: fit on the Y52212315 family only (both parents among the offered haplotypes, as in the real
# progeny); in the HP1 family the parents-only panel lacks the father altogether
FIT_IN_PANEL_ONLY = {"grape_parents", "maize_parents"}
FEATS = ["p_lost_flank_l", "post_min", "read_llr_slog", "seg_llr_slog", "short_seg_markers_l", "short_seg_inf_l", "identical_at_flank",
         "exp_changes_flank", "pass1_change"]
D["p_lost_flank_l"] = lgt(D.p_lost_flank)
D["short_seg_markers_l"] = np.log1p(D.short_seg_markers)
D["short_seg_inf_l"] = np.log1p(D.short_seg_informative_reads)
D["half"] = ["real" if not s.startswith("sim") else ("fit" if int(s[3:]) <= 10 else "test") for s in D["sample"]]
D["family"] = D.cohort.map(FAMS).fillna("real")


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


# ---------------- A. simulated ----------------
models, rows = {}, []
for st in SIM:
    x = D[D.set == st]
    fit = x[x.half == "fit"]
    if st in FIT_IN_PANEL_ONLY:
        fit = fit[fit.family == "Y52212315"]
    lr = LogisticRegression(C=1.0, max_iter=2000)
    mu, sd = fit[FEATS].mean(), fit[FEATS].std().replace(0, 1)
    lr.fit(((fit[FEATS] - mu) / sd).to_numpy(), fit.true_change.to_numpy())
    models[st] = (lr, mu, sd)
    for fam_sel in ("both", "Y52212315", "HP1"):
        for half in ("all", "fit", "test"):
            y = x if fam_sel == "both" else x[x.family == fam_sel]
            y = y if half == "all" else y[y.half == half]
            r = dict(set=st, model=LABEL[st], family=fam_sel, samples=half, changes=len(y), true_changes=int(y.true_change.sum()))
            for sc in SCORES:
                r[sc] = auc(y.true_change.to_numpy(), y[sc].to_numpy())
            r["combined"] = auc(y.true_change.to_numpy(), lr.predict_proba(((y[FEATS] - mu) / sd).to_numpy())[:, 1])
            rows.append(r)
AUC = pd.DataFrame(rows)
AUC.to_csv(V / "auc_per_score.tsv", sep="\t", index=False, float_format="%.3f")
coef = pd.DataFrame({st: dict(zip(FEATS, m[0].coef_[0])) | {"intercept": m[0].intercept_[0]} for st, m in models.items()})
coef.to_csv(V / "combined_score_coefficients.tsv", sep="\t", float_format="%.3f")


def combined(x, st):
    lr, mu, sd = models[st]
    return lr.predict_proba(((x[FEATS] - mu) / sd).to_numpy())[:, 1]


D["confidence"] = np.nan
for st in SIM:
    k = D.set == st
    D.loc[k, "confidence"] = combined(D[k], st)
for st, fitset in REAL.items():
    k = D.set == st
    if k.any():
        D.loc[k, "confidence"] = combined(D[k], fitset)


def threshold_table(x, score, thrs, st):
    out = []
    samples = INFO[(INFO.set == st)]
    pairs = set(zip(x.cohort, x["sample"]))
    for t in thrs:
        keep = x[x[score] >= t]
        tp = fp = nt = 0; kept_chr, true_chr = [], []
        for (co, s), si in samples.groupby(["cohort", "sample"]):
            if (co, s) not in pairs:
                continue
            tr = TR[(TR.set == st) & (TR.cohort == co) & (TR["sample"] == s)].to_dict("records")
            kk = keep[(keep.cohort == co) & (keep["sample"] == s)]
            lab = match_greedy(None, kk, tr)[0] if len(kk) else np.zeros(0)
            tp += lab.sum(); fp += len(kk) - lab.sum(); nt += len(tr)
            kept_chr.append(len(kk) / NCHR); true_chr.append(len(tr) / NCHR)
        out.append(dict(set=st, model=LABEL[st], score=score, threshold=t, kept=int(tp + fp), true_kept=int(tp), false_kept=int(fp),
                        precision=tp / max(1, tp + fp), recall=tp / max(1, nt),
                        kept_per_chr_median=np.median(kept_chr), true_per_chr_median=np.median(true_chr),
                        kept_per_chr_mean=np.mean(kept_chr), true_per_chr_mean=np.mean(true_chr)))
    return out


TT = []
for st in SIM:
    best = AUC[(AUC.set == st) & (AUC.family == "both") & (AUC.samples == "fit")][list(SCORES)].T.iloc[:, 0].idxmax()
    qs = np.nanquantile(D[(D.set == st) & (D.half == "fit")][best], [0.25, 0.5, 0.75])
    for half in ("test", "fit"):
        x = D[(D.set == st) & (D.half == half)]
        for fam_sel in ("Y52212315", "HP1"):
            y = x[x.family == fam_sel]
            for r in threshold_table(y, "confidence", [0, 0.3, 0.5, 0.7, 0.9], st):
                TT.append(dict(samples=half, family=fam_sel, **r))
            for r in threshold_table(y, best, [-np.inf] + list(qs), st):
                TT.append(dict(samples=half, family=fam_sel, **r))
TT = pd.DataFrame(TT)
TT.to_csv(V / "thresholds_simulated.tsv", sep="\t", index=False, float_format="%.3f")

# missed changes (converse): posterior and read scan at true changes the calls did not find vs control gaps
mr = []
for st in SIM:
    m = MISS[MISS.set == st]
    for fam_sel in ("Y52212315", "HP1"):
        y = m[m.cohort.map(FAMS) == fam_sel]
        yt = (y.kind == "missed_true").to_numpy().astype(int)
        mi, co = y[y.kind == "missed_true"], y[y.kind == "control"]
        mr.append(dict(set=st, model=LABEL[st], family=fam_sel, missed_true=len(mi), controls=len(co),
                       missed_per_sample=len(mi) / 20,
                       auc_posterior_any_change=auc(yt, y.p_change_max.to_numpy()),
                       auc_read_scan=auc(yt, y.read_scan_llr.to_numpy()),
                       missed_posterior_median=mi.p_change_max.median(), control_posterior_median=co.p_change_max.median(),
                       missed_posterior_ge_0_2=(mi.p_change_max >= 0.2).mean(), control_posterior_ge_0_2=(co.p_change_max >= 0.2).mean(),
                       missed_read_scan_median=mi.read_scan_llr.median(), control_read_scan_median=co.read_scan_llr.median(),
                       missed_read_scan_gt_10=(mi.read_scan_llr > 10).mean(), control_read_scan_gt_10=(co.read_scan_llr > 10).mean(),
                       **{f"missed_{c}": int((mi.category == c).sum()) for c in ("mat_between", "mat_within", "pat_within")}))
MR = pd.DataFrame(mr)
MR.to_csv(V / "missed_changes.tsv", sep="\t", index=False, float_format="%.3f")

# ---------------- B. real progeny ----------------
SP = pd.read_csv("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/pilot1_batch2/phase_split.tsv", sep="\t")
split = dict(zip(SP.name, SP.split))
PARENTS = ["Vvini-F235", "Vpias-DVIT2027"]


def parent_switch(r, p):
    a = {x for x in r.left_pair.split("|") if acc(x) == p}; b = {x for x in r.right_pair.split("|") if acc(x) == p}
    return bool(a) and bool(b) and a != b


real = D[D.cohort == "real"].copy()
for p in PARENTS:
    real["sw_" + p] = [parent_switch(r, p) for r in real.itertuples()]
real["split"] = real["sample"].map(split)
TASKS = pd.read_csv(OUT / "tasks.tsv", sep="\t")
PMAP = pd.read_csv("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/pilot1_batch2/phase_map.tsv", sep="\t")


def parent_events(st, lib):
    """Parent haplotype switches counted exactly as phase_switch_check.py (per parent: change of that parent's called
    haplotype between consecutive calls that hold it), each carrying the highest confidence among the called changes
    in its span; at_point = the span overlaps a mapped phase point of that parent; at_block = a change in the span is
    at a replicated phase block."""
    dd = TASKS[(TASKS.set == st) & (TASKS["sample"] == lib)].decode_dir.iloc[0]
    c = pd.read_csv(Path(dd) / "calls.tsv", sep="\t")
    c = c[(c.parent1 != "NA") & (c.parent2 != "NA")].sort_values(["contig", "pos", "src_row"]).reset_index(drop=True)
    pr = [tuple(sorted(x)) for x in zip(c.parent1, c.parent2)]
    ct = c.contig.to_numpy()
    chg = [k for k in range(len(c) - 1) if ct[k] == ct[k + 1] and pr[k] != pr[k + 1]]
    x = D[(D.set == st) & (D["sample"] == lib)]
    assert len(x) == len(chg) and (x.left_pos.to_numpy() == c.pos.to_numpy()[chg]).all()
    conf = dict(zip(chg, x.confidence.to_numpy())); blk = dict(zip(chg, x.at_replicated_block.to_numpy()))
    ev = []
    for p in PARENTS:
        f = np.where(c.parent1.str.startswith(p), c.parent1, np.where(c.parent2.str.startswith(p), c.parent2, ""))
        idx = np.flatnonzero(f != "")
        pts = PMAP[PMAP.parent == p]
        for i, j in zip(idx[:-1], idx[1:]):
            if ct[i] != ct[j] or f[i] == f[j]:
                continue
            ks = [k for k in range(i, j) if k in conf]
            lo, hi = c.pos[i], c.pos[j]
            ev.append(dict(parent=p, conf=max(conf[k] for k in ks), at_point=bool(((pts.chrom == ct[i]) & (pts.left <= hi) & (pts.right >= lo)).any()),
                           at_block=any(blk[k] for k in ks)))
    return pd.DataFrame(ev)


thr_rows = []
second = {"T20_18_H04", "T20_19_C05"}
for st in REAL:
    libs = sorted(set(INFO[INFO.set == st]["sample"]) - second)
    EV = {lib: parent_events(st, lib) for lib in libs}
    for split_sel in ("heldout", "discovery", "all"):
        ll = [l for l in libs if split_sel == "all" or split.get(l) == split_sel]
        for t in (0, 0.3, 0.5, 0.7, 0.9):
            per = []
            for lib in ll:
                e = EV[lib]; e = e[e.conf >= t]
                y = D[(D.set == st) & (D["sample"] == lib) & (D.confidence >= t)]
                per.append((len(e) / 38, (~e.at_point).sum() / 38, (~e.at_point & ~e.at_block).sum() / 38, len(y) / NCHR))
            per = np.array(per)
            thr_rows.append(dict(set=st, model=LABEL[st], plants=split_sel, libraries=len(ll), confidence_threshold=t,
                                 switches_per_chr_per_parent=np.median(per[:, 0]),
                                 excl_phase_points=np.median(per[:, 1]),
                                 excl_phase_points_and_replicated_blocks=np.median(per[:, 2]),
                                 all_changes_per_chr=np.median(per[:, 3])))
RT = pd.DataFrame(thr_rows)
RT.to_csv(R / "switches_per_chr_per_parent.tsv", sep="\t", index=False, float_format="%.3f")

# recurrence vs the mapped phase points / replicated blocks
rec_rows = []
for st in REAL:
    x = real[(real.set == st)]
    art = ((x.at_phase_point == 1) | (x.at_replicated_block == 1)).astype(int).to_numpy()
    for thr in (0.1, 0.25, 0.5):
        f = (x.recur_share >= thr).to_numpy()
        rec_rows.append(dict(set=st, model=LABEL[st], changes=len(x), at_point_or_block=int(art.sum()),
                             auc_recur_share=auc(art, x.recur_share.to_numpy()), recur_threshold=thr,
                             flagged_share_at_point_or_block=f[art == 1].mean() if art.sum() else np.nan,
                             flagged_share_elsewhere=f[art == 0].mean(),
                             auc_confidence_low_at_point_or_block=auc(art, -x.confidence.to_numpy())))
    # per mapped phase point: called in how many held-out libraries, and flagged recurrent there
P = pd.read_csv("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/pilot1_batch2/phase_map.tsv", sep="\t")
pp = []
for st in REAL:
    x = real[(real.set == st) & (real.at_phase_point == 1)]
    for pt in P.itertuples():
        y = x[(x.chrom == pt.chrom) & (x.left_pos <= pt.right) & (x.right_pos >= pt.left) & (x["sw_" + pt.parent])]
        pp.append(dict(set=st, parent=pt.parent, chrom=pt.chrom, pos=pt.pos, libraries_with_change=y["sample"].nunique(),
                       median_recur_share=y.recur_share.median() if len(y) else np.nan,
                       flagged_recurrent_25=(y.recur_share >= 0.25).mean() if len(y) else np.nan,
                       median_confidence=y.confidence.median() if len(y) else np.nan))
PP = pd.DataFrame(pp); PP.to_csv(R / "phase_points.tsv", sep="\t", index=False, float_format="%.3f")
pd.DataFrame(rec_rows).to_csv(R / "recurrence_vs_phase_artefacts.tsv", sep="\t", index=False, float_format="%.3f")

# repeat-well agreement
rw = []
for st in REAL:
    x = real[real.set == st]
    for a, b in (("T20_18_A05", "T20_18_H04"), ("T20_19_B05", "T20_19_C05")):
        for t in (0, 0.5, 0.7, 0.9):
            A, B = x[(x["sample"] == a) & (x.confidence >= t)], x[(x["sample"] == b) & (x.confidence >= t)]
            def agree(P_, Q_):
                n = 0
                for r in P_.itertuples():
                    q = Q_[(Q_.chrom == r.chrom) & (Q_.changed_from.map(acc) == acc(r.changed_from.split("+")[0])) &
                           (np.maximum(0, np.maximum(Q_.rank_left - r.rank_right, r.rank_left - Q_.rank_right)) <= 1)]
                    n += len(q) > 0
                return n
            rw.append(dict(set=st, model=LABEL[st], plant=a[:6], confidence_threshold=t, changes_well1=len(A), changes_well2=len(B),
                           found_in_other_well_1=agree(A, B), found_in_other_well_2=agree(B, A),
                           agreement=(agree(A, B) + agree(B, A)) / max(1, len(A) + len(B))))
pd.DataFrame(rw).to_csv(R / "repeat_well_agreement.tsv", sep="\t", index=False, float_format="%.3f")

# ---------------- per-sample tables ----------------
# recommended thresholds (chosen on the simulated tables; the probability scale differs per fit: the many-haplotype fits
# include the HP1 family's many stand-in changes, so their probabilities run lower)
REC_THR = {"grape_all61": 0.3, "maize_best25": 0.3, "grape_parents": 0.7, "maize_parents": 0.7, "grape_parents4": 0.7, "maize_parents4": 0.7}
D["high_confidence"] = (D.confidence >= D.set.map(REC_THR)).astype(int)
COLS = ["chrom", "start", "end", "left_pair", "right_pair", "changed_from", "changed_to", "change_type", "confidence", "high_confidence",
        "p_lost_flank", "p_lost_step", "p_change_flank", "p_change_step", "post_left", "post_right", "exp_changes_flank",
        "pass1_change", "read_llr", "read_llr_left", "read_llr_right", "flank_reads_new_right", "flank_reads_old_right",
        "flank_reads_old_left", "flank_reads_new_left", "flank_informative_reads", "identical_at_flank", "seg_llr",
        "left_seg_markers", "right_seg_markers", "left_seg_bp", "right_seg_bp", "short_seg_markers", "short_seg_bp",
        "short_seg_informative_reads", "short_seg_own_support", "short_seg_is_chrom_end", "recur_samples", "recur_share",
        "at_phase_point", "at_replicated_block", "read_error_rate", "category", "true_change", "true_category", "any_true_within_1mb"]
NAMES = {"grape_all61": "grape_model_all61", "grape_parents": "grape_model_parents", "maize_best25": "maize_model_best25",
         "maize_parents": "maize_model_parents", "grape_parents4": "grape_model_parents", "maize_parents4": "maize_model_parents"}
for (st, co, s), x in D.groupby(["set", "cohort", "sample"]):
    d = OUT / "tables" / "real_progeny" / NAMES[st] if co == "real" else OUT / "tables" / "simulated" / NAMES[st] / FAMS[co]
    d.mkdir(parents=True, exist_ok=True)
    cols = [c for c in COLS if c in x.columns and (co != "real" or c not in ("category", "true_change", "true_category", "any_true_within_1mb"))]
    if co != "real":
        cols = [c for c in cols if c not in ("at_phase_point", "at_replicated_block")]
    y = x.sort_values(["chrom", "start"])[cols].rename(columns={"chrom": "#chrom"})
    y.to_csv(d / f"{s}.changes.tsv", sep="\t", index=False, float_format="%.4g")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(AUC[AUC.samples == "test"].to_string())
print(TT.to_string()); print(MR.to_string()); print(RT.to_string()); print(pd.DataFrame(rec_rows).to_string())
print(pd.DataFrame(rw).to_string())
