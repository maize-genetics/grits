"""Per-change confidence table for GRITS grape founder calls (one row per called founder-pair change = boundary between
consecutive BED segments of a chromosome), from crossover_decode.py outputs + the sample's own reads.

  crossover_scores.py OUT_ROOT TASKS.tsv [WORKERS]
TASKS.tsv columns: set, cohort, sample, plant, decode_dir, source_dir, truth_dir (or "-")
  set       call set (grape_all61, grape_parents, maize_best25, maize_parents, grape_parents4, maize_parents4)
  cohort    samples compared for recurrence (simulated family, or "real")
  plant     plant id (other libraries of the same plant are not counted as recurrence)
Writes OUT_ROOT/tables/<set>/<cohort>/<sample>.changes.tsv (all columns), OUT_ROOT/missed/<set>.missed.tsv (simulated:
true changes the calls did not find, with posterior and read-scan scores, plus control gaps).

Read model (model-independent; uses only the sample's reads, rows = groups of reads with the same founder MATCH set
in a 256-bp bin): a read comes from either haplotype of the pair with probability 1/2 and MATCHes its founder with
probability 1-e, any other founder (DIV or DEL) with probability e; e is estimated per sample as the read-weighted
share of called rows that match neither called founder (learned from the sample, clipped to 0.001-0.25).
"""
import collections, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

GRAPE = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape")
FLANK_LOCI = 3            # loci (markers; off-target bins count as their own locus) per side for read support
RECUR_MARKERS = 3         # recurrence: another sample's change of the same kind within this many markers
MB = 1_000_000
MAXD = 1000
acc = lambda n: n.rsplit("-hap", 1)[0]
MATACC = {"Vvini-F235", "Vpias-DVIT2027"}
PATACC = {"test_F235xDVIT2027xHP1_F2": "Vripa-HP1", "test_F235xDVIT2027xY52212315_F2": "Hybrd-Y52212315"}

mk = pd.read_csv(GRAPE / "training_pilot/calibration/markers.tsv", sep="\t")
mpos = ((mk.start + mk.end) // 2).to_numpy()
bychr = {c: np.array(sorted(g.index, key=lambda i: mk.start[i])) for c, g in mk.groupby("chrom")}
mrank = np.zeros(len(mk), int)
for c, ms in bychr.items():
    mrank[ms] = np.arange(len(ms))


def assign_rows(contig, pos):
    out = np.full(len(pos), -1)
    for ch in np.unique(contig):
        idx = np.flatnonzero(contig == ch)
        if ch not in bychr:
            continue
        ms = bychr[ch]; st, en = mk.start.to_numpy()[ms], mk.end.to_numpy()[ms]
        lo = pos[idx]; hi = lo + 256
        d = np.maximum(0, np.maximum(st[None, :] - hi[:, None], lo[:, None] - en[None, :]))
        j = d.argmin(1); ok = d[np.arange(len(idx)), j] <= MAXD
        out[idx[ok]] = ms[j[ok]]
    return out


def nearest_rank(ch, p):
    ms = bychr[ch]
    return int(np.abs(mpos[ms] - p).argmin())


# ---------------- truth (as accuracy/scripts/score_simulated.py) ----------------
def truth_breaks(tb):
    ev = []
    for ch, g in tb.groupby("chrom", sort=False):
        g = g.sort_values("start")
        for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            if a.hapA != b.hapA:
                ev.append((ch, int(b.start), "A", "mat_between" if acc(a.hapA) != acc(b.hapA) else "mat_within"))
            if a.hapB != b.hapB:
                ev.append((ch, int(b.start), "B", "pat_within" if acc(a.hapB) == acc(b.hapB) else "pat_between"))
    return ev


def visible_truth(c, mt, tb):
    """true changes visible at the sample's called markers (scorer's definition): list of dicts."""
    on = c[c.m >= 0]
    mc = {}
    for m, g in on.groupby("m", sort=False):
        mc[m] = collections.Counter(tuple(sorted(p)) for p in zip(g.parent1, g.parent2)).most_common(1)[0][0]
    ms = np.array(sorted(mc, key=lambda m: (mk.chrom[m], mk.start[m])))
    chm = mk.chrom.to_numpy()[ms]; pos = mpos[ms]
    same = chm[1:] == chm[:-1]
    vis = []
    for ch, bp, side, cat in truth_breaks(tb):
        k = np.flatnonzero(same & (chm[:-1] == ch) & (pos[:-1] < bp) & (pos[1:] >= bp))
        if len(k) == 0:
            continue
        k = k[0]; col = "hapA" if side == "A" else "hapB"
        if mt[col][ms[k]] != mt[col][ms[k + 1]]:
            vis.append(dict(chrom=ch, bp=bp, category=cat, rank_left=int(mrank[ms[k]]), rank_right=int(mrank[ms[k + 1]]),
                            from_hap=mt[col][ms[k]], to_hap=mt[col][ms[k + 1]]))
    return vis


def compatible(called_cat, true_cat):
    if called_cat in ("double", "mixed"):
        return True
    if called_cat == "pat_other":
        return true_cat.startswith("pat")
    return called_cat == true_cat


def near(ch_c, lp, rp, rl, rr, t):
    if ch_c != t["chrom"]:
        return False, np.inf
    dbp = max(0, lp - t["bp"], t["bp"] - (rp + 256))
    gap = 0 if (t["rank_left"] < rr and t["rank_right"] > rl) else min(abs(rl - t["rank_right"]), abs(t["rank_left"] - rr))
    return (dbp <= MB or gap <= 1), dbp


def match_greedy(ch, chg, truths):
    """one-to-one: each true change matches at most one called change (nearest first). chg: DataFrame rows."""
    cand = []
    for j, r in enumerate(chg.itertuples()):
        for t_i, t in enumerate(truths):
            if not compatible(r.category, t["category"]):
                continue
            ok, d = near(r.chrom, r.left_pos, r.right_pos, r.rank_left, r.rank_right, t)
            if ok:
                cand.append((d, j, t_i))
    cand.sort()
    lab = np.zeros(len(chg), int); tm = np.full(len(chg), -1); used = set()
    for d, j, t_i in cand:
        if lab[j] or t_i in used:
            continue
        lab[j] = 1; tm[j] = t_i; used.add(t_i)
    return lab, tm, used


# ---------------- per sample ----------------
def score_sample(task):
    st, cohort, sample, plant, dec, src, tdir = task
    dec, src = Path(dec), Path(src)
    c = pd.read_csv(dec / "calls.tsv", sep="\t")
    c = c[(c.parent1 != "NA") & (c.parent2 != "NA")].sort_values(["contig", "pos", "src_row"]).reset_index(drop=True)
    pc = pd.read_csv(dec / "posterior_changes.tsv", sep="\t")
    rp = pd.read_csv(dec / "rows_posterior.tsv", sep="\t")
    assert (rp.src_row.to_numpy() == c.src_row.to_numpy()).all()
    arr = np.load(src / "reads.npy", mmap_mode="r")
    names = pd.read_csv(src / "reads.npy.gametes.tsv", sep="\t").sort_values("gameteIndex").sampleName.tolist()
    K = len(names); gi = {n: i for i, n in enumerate(names)}
    rows = c.src_row.to_numpy()
    nread = np.asarray(arr[rows, :K]).max(1).astype(float)
    M = np.asarray(arr[rows, K:2 * K]) == 1
    i1, i2 = c.parent1.map(gi).to_numpy(), c.parent2.map(gi).to_numpy()
    hitc = M[np.arange(len(c)), i1] | M[np.arange(len(c)), i2]
    e = float(np.clip((nread * ~hitc).sum() / max(1.0, nread.sum()), 1e-3, 0.25))
    contig = c.contig.to_numpy(); pos = c.pos.to_numpy()
    c["m"] = assign_rows(contig, pos)
    # loci: marker, else the row's own bin
    locus = np.where(c.m >= 0, c.m, -(1 + pos // 256)).astype(np.int64)
    rank = np.array([mrank[m] if m >= 0 else nearest_rank(ch, p + 128) for m, ch, p in zip(c.m, contig, pos)])
    pr = [tuple(sorted(x)) for x in zip(c.parent1, c.parent2)]
    lpM, lpE = np.log(1 - e), np.log(e)

    def ll_pair(r, pair):                      # [len(r)] log P(row reads | pair), n reads per row
        idx = [gi[x] for x in pair]
        p = 0.5 * (np.where(M[r, idx[0]], 1 - e, e) + np.where(M[r, idx[1]], 1 - e, e))
        return nread[r] * np.log(p)

    def supp(r, leaving, entering):            # reads supporting the entering / the leaving founder(s)
        Ml = M[np.ix_(r, [gi[x] for x in leaving])].any(1); Me = M[np.ix_(r, [gi[x] for x in entering])].any(1)
        return float((nread[r] * (Me & ~Ml)).sum()), float((nread[r] * (Ml & ~Me)).sum())

    def flank(rr, side):                        # rows of the FLANK_LOCI nearest loci, rr ordered away from the boundary
        out, seen = [], []
        for r in rr:
            if locus[r] not in seen:
                if len(seen) == FLANK_LOCI:
                    break
                seen.append(locus[r])
            out.append(r)
        return np.array(out, int)

    pck = {(a, b, cc): k for k, (a, b, cc) in enumerate(zip(pc.left_src_row, pc.right_src_row, pc.contig))}
    out = []
    for ch in pd.unique(contig):
        ix = np.flatnonzero(contig == ch)
        cut = [k for k in range(len(ix) - 1) if pr[ix[k]] != pr[ix[k + 1]]]
        bounds = [-1] + cut + [len(ix) - 1]
        for n_, k in enumerate(cut):
            i, j = ix[k], ix[k + 1]
            A, B = pr[i], pr[j]
            la, lb_ = list(A), list(B)
            for x in B:
                if x in la: la.remove(x)
            for x in A:
                if x in lb_: lb_.remove(x)
            leaving, entering = la, lb_
            if len(leaving) == 1:
                a, b = leaving[0], entering[0]
                ctype = "within_accession" if acc(a) == acc(b) else "between_accessions"
                if acc(a) in MATACC and acc(b) in MATACC:
                    cat = "mat_within" if acc(a) == acc(b) else "mat_between"
                elif cohort in PATACC and acc(a) == acc(b) == PATACC[cohort]:
                    cat = "pat_within"
                elif acc(a) not in MATACC and acc(b) not in MATACC:
                    cat = "pat_other"
                else:
                    cat = "mixed"
            else:
                ctype, cat = "both_haplotypes", "double"
            seg_l = ix[bounds[n_] + 1:k + 1]; seg_r = ix[k + 1:bounds[n_ + 2] + 1]
            fl, fr = flank(seg_l[::-1], "L"), flank(seg_r, "R")
            llr_r = float((ll_pair(fr, B) - ll_pair(fr, A)).sum()); llr_l = float((ll_pair(fl, A) - ll_pair(fl, B)).sum())
            r_new, r_old = supp(fr, leaving, entering); l_new, l_old = supp(fl, leaving, entering)
            sl_new, sl_old = supp(seg_l, leaving, entering); sr_new, sr_old = supp(seg_r, leaving, entering)
            seg_llr_r = float((ll_pair(seg_r, B) - ll_pair(seg_r, A)).sum()); seg_llr_l = float((ll_pair(seg_l, A) - ll_pair(seg_l, B)).sum())
            nloc = lambda s: len(set(locus[s]))
            bp = lambda s: int(pos[s[-1]] + 256 - pos[s[0]])
            short_is_left = nloc(seg_l) <= nloc(seg_r)
            ss = seg_l if short_is_left else seg_r
            p = pc.iloc[pck[(int(c.src_row[i]), int(c.src_row[j]), ch)]]
            out.append(dict(
                chrom=ch, start=int(pos[i]), end=int(pos[j]) + 256, sample=sample, set=st, left_pair="|".join(A),
                right_pair="|".join(B), changed_from="+".join(leaving), changed_to="+".join(entering), change_type=ctype,
                category=cat, left_pos=int(pos[i]), right_pos=int(pos[j]), rank_left=int(rank[i]), rank_right=int(rank[j]),
                p_change_step=p.p_change_step, p_change_flank=p.p_change_flank, p_lost_step=p.p_lost_step,
                p_lost_flank=p.p_lost_flank, post_left=p.post_left, post_right=p.post_right,
                exp_changes_flank=p.exp_changes_flank, pass1_change=int(p.pass1_change),
                read_llr_left=llr_l, read_llr_right=llr_r, read_llr=min(llr_l, llr_r),
                flank_reads_new_right=r_new, flank_reads_old_right=r_old, flank_reads_old_left=l_old, flank_reads_new_left=l_new,
                flank_informative_reads=r_new + r_old + l_new + l_old,
                identical_at_flank=int(r_new + r_old + l_new + l_old == 0),
                seg_llr=min(seg_llr_l, seg_llr_r),
                left_seg_markers=nloc(seg_l), right_seg_markers=nloc(seg_r), left_seg_bp=bp(seg_l), right_seg_bp=bp(seg_r),
                short_seg_markers=nloc(ss), short_seg_bp=bp(ss),
                short_seg_informative_reads=(sl_new + sl_old) if short_is_left else (sr_new + sr_old),
                short_seg_own_support=((sl_old / max(1.0, sl_new + sl_old)) if short_is_left else (sr_new / max(1.0, sr_new + sr_old))),
                short_seg_is_chrom_end=int((short_is_left and bounds[n_] == -1) or (not short_is_left and bounds[n_ + 2] == len(ix) - 1)),
                read_error_rate=e))
    D = pd.DataFrame(out)
    if len(D):
        D.insert(4, "cohort", cohort); D.insert(5, "plant", plant)
    info = dict(set=st, cohort=cohort, sample=sample, plant=plant, n_changes=len(D), read_error_rate=e)
    miss = []
    if tdir != "-":
        mt = pd.read_csv(Path(tdir) / "marker_truth.tsv", sep="\t")
        tb = pd.read_csv(Path(tdir) / "truth.bed", sep="\t", header=None, names=["chrom", "start", "end", "hapA", "hapB"])
        vis = visible_truth(c.assign(m=c.m), mt, tb)
        info["true_vis"] = len(vis)
        info["truth"] = [dict(set=st, cohort=cohort, sample=sample, idx=k, **t) for k, t in enumerate(vis)]
        lab = np.zeros(len(D), int); tcat = np.array([""] * len(D), object); used = set()
        any1mb = np.zeros(len(D), int)
        if len(D):
            lab, tm, used = match_greedy(None, D, vis)
            tcat = np.array([vis[t]["category"] if t >= 0 else "" for t in tm], object)
            for j, r in enumerate(D.itertuples()):
                any1mb[j] = int(any(t["chrom"] == r.chrom and max(0, r.left_pos - t["bp"], t["bp"] - r.right_pos - 256) <= MB for t in vis))
            D["true_change"] = lab; D["true_category"] = tcat; D["any_true_within_1mb"] = any1mb; D["true_idx"] = tm
        # missed true changes: posterior and read scan at the true breakpoint (called rows either side)
        pch = rp.p_change_to_next.to_numpy()
        def scan(ch, bp):
            ix = np.flatnonzero(contig == ch)
            k = np.searchsorted(pos[ix], bp) - 1
            if k < 0 or k + 1 >= len(ix):
                return None
            i, j = ix[k], ix[k + 1]
            lo, hi = max(0, k - 2), min(len(ix) - 1, k + 2)
            pmax = float(np.nanmax(pch[ix[lo:hi]])) if hi > lo else np.nan
            psum = float(np.nansum(pch[ix[lo:hi]]))
            fl, fr = flank(ix[:k + 1][::-1], "L"), flank(ix[k + 1:], "R")
            A = pr[i]
            best = -np.inf
            cand = [n for n in names if (M[np.r_[fl, fr], gi[n]]).any()]
            for keep_i in range(2):
                for y in cand:
                    if y in A:
                        continue
                    Bp = tuple(sorted((A[keep_i], y)))
                    v = min(float((ll_pair(fl, A) - ll_pair(fl, Bp)).sum()), float((ll_pair(fr, Bp) - ll_pair(fr, A)).sum()))
                    best = max(best, v)
            return dict(p_change_max=pmax, p_change_sum=psum, read_scan_llr=best, called_change_here=int(pr[i] != pr[j]))
        for t_i, t in enumerate(vis):
            if t_i in used:
                continue
            s = scan(t["chrom"], t["bp"])
            if s:
                miss.append(dict(set=st, cohort=cohort, sample=sample, kind="missed_true", chrom=t["chrom"], bp=t["bp"],
                                 category=t["category"], **s))
        rng = np.random.default_rng(abs(hash(sample)) % 2**32)
        tries = 0; nctl = 0
        while nctl < 40 and tries < 400:
            tries += 1
            r0 = rng.integers(0, len(c) - 1)
            ch, bp_ = contig[r0], int(pos[r0]) + 1
            if any(t["chrom"] == ch and abs(t["bp"] - bp_) <= MB for t in vis):
                continue
            if len(D) and ((D.chrom == ch) & ((D.left_pos - bp_).abs() <= MB)).any():
                continue
            s = scan(ch, bp_)
            if s and not s["called_change_here"]:
                miss.append(dict(set=st, cohort=cohort, sample=sample, kind="control", chrom=ch, bp=bp_, category="", **s)); nctl += 1
    return D, info, miss


def recurrence(D, real_points, real_blocks):
    """other samples of the same set+cohort (other plants) with a change of the same kind within RECUR_MARKERS markers."""
    D = D.copy()
    D["kind_key"] = [("within:" + acc(f)) if t == "within_accession" else
                     ("between:" + "|".join(sorted({acc(f), acc(to)}))) if t == "between_accessions" else "double"
                     for f, to, t in zip(D.changed_from, D.changed_to, D.change_type)]
    rec = np.zeros(len(D), int); nother = np.zeros(len(D), int)
    for (st, co), g in D.groupby(["set", "cohort"]):
        plants = g.plant.unique()
        for ch_kind, h in g.groupby(["chrom", "kind_key"]):
            rl, rr, pl = h.rank_left.to_numpy(), h.rank_right.to_numpy(), h.plant.to_numpy()
            for a, idx in enumerate(h.index):
                d = np.maximum(0, np.maximum(rl - rr[a], rl[a] - rr))
                ok = (d <= RECUR_MARKERS) & (pl != pl[a])
                rec[D.index.get_loc(idx)] = len(set(pl[ok]))
        for idx in g.index:
            nother[D.index.get_loc(idx)] = len(plants) - 1
    D["recur_samples"] = rec
    D["recur_share"] = rec / np.maximum(1, nother)
    D = D.drop(columns="kind_key")
    if real_points is not None:
        at_pt = np.zeros(len(D), int); at_blk = np.zeros(len(D), int)
        for k, r in enumerate(D.itertuples()):
            accs = {acc(x) for x in (r.changed_from + "+" + r.changed_to).split("+")} if r.change_type == "within_accession" else \
                   {acc(x) for x in r.changed_from.split("+")} & {acc(x) for x in r.changed_to.split("+")}
            if r.change_type == "both_haplotypes":
                accs = {acc(x) for x in r.changed_from.split("+")}
            for p in accs:
                pts = real_points[(real_points.parent == p) & (real_points.chrom == r.chrom)]
                if ((pts.left <= r.right_pos) & (pts.right >= r.left_pos)).any():
                    at_pt[k] = 1
                bb = real_blocks[(real_blocks.parent == p) & (real_blocks.chrom == r.chrom)]
                if (((bb.a >= r.rank_left - 1) & (bb.a <= r.rank_right + 1)) | ((bb.b >= r.rank_left - 1) & (bb.b <= r.rank_right + 1))).any():
                    at_blk[k] = 1
        D["at_phase_point"] = at_pt; D["at_replicated_block"] = at_blk
    return D


if __name__ == "__main__":
    OUT, TASKS = Path(sys.argv[1]), sys.argv[2]
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    T = pd.read_csv(TASKS, sep="\t")
    tasks = [tuple(r) for r in T[["set", "cohort", "sample", "plant", "decode_dir", "source_dir", "truth_dir"]].itertuples(index=False)]
    with Pool(W) as pool:
        res = pool.map(score_sample, tasks, chunksize=1)
    D = pd.concat([r[0] for r in res if len(r[0])], ignore_index=True)
    truth = [t for r in res for t in r[1].pop("truth", [])]
    info = pd.DataFrame([r[1] for r in res])
    P = pd.read_csv(GRAPE / "pilot1_batch2/phase_map.tsv", sep="\t")
    Bk = pd.read_csv(GRAPE / "pilot1_batch2/phase_blocks_candidates.tsv", sep="\t")
    Bk = Bk[Bk.replicated].copy()
    Bk["a"] = [nearest_rank(ch, s) for ch, s in zip(Bk.chrom, Bk.start)]
    Bk["b"] = [nearest_rank(ch, s) for ch, s in zip(Bk.chrom, Bk.end)]
    D = recurrence(D, P, Bk)
    (OUT / "all").mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "all/changes_all.tsv.gz", sep="\t", index=False, float_format="%.6g")
    info.to_csv(OUT / "all/samples.tsv", sep="\t", index=False)
    if truth:
        pd.DataFrame(truth).to_csv(OUT / "all/true_changes.tsv", sep="\t", index=False)
    miss = pd.DataFrame([m for r in res for m in r[2]])
    if len(miss):
        miss.to_csv(OUT / "all/missed_and_control_gaps.tsv", sep="\t", index=False, float_format="%.6g")
    print("changes", len(D), "samples", len(info))
