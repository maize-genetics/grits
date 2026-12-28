"""Are grape-v1's recurrent short parents-only excursions on the real F2-35 x DVIT2027 progeny unmapped assembly phase blocks?

  phase_blocks.py            (CPU only; reads existing calls and read matrices; writes pilot1_batch2/phase_blocks_candidates.tsv)

1. Discovery (20 plants, phase_split.tsv): from grape-v1 parents-only calls, excursions = internal haplotype segments of one parent
   (switch in and switch out) of <= MAXLEN markers whose two boundaries are not at a mapped phase point (phase_map.tsv). Excursions
   of the same parent whose start AND end markers agree within +-TOL markers are clustered; clusters with >= MINP plants are the
   candidate blocks.
2. Reads-only test (raw per-marker haplotype calls in phase_raw.npz, the same calls phase_correct.py used): per plant and block, the
   flank call = majority raw call over the FLANK nearest informative markers on each side (left and right must agree, else the plant
   is skipped: a crossover there); inside call = majority raw call over informative markers in the block. Flip = inside != flank.
   Also: share of plants whose inside call is the same label (hap1 or hap2) whatever the flank (a label-constant artefact gives
   that; a mis-phased block gives inside = 3 - flank). Controls: 30 random intervals per block, same chromosome and marker length,
   not overlapping a block or a mapped point.
   Model calls (grape-v1, maize) at the block on the same plants: excursion called = per-marker model call inside != flank.
3. Marker features: informative share (raw call != 0 over all real libraries), reads per marker, rows (alignment groups) per marker,
   share of the parent's informative reads where both haplotypes MATCH (tie), share of rows without a lift anchor for the parent's
   haplotypes, and the markers' distance to the chromosome ends.
4. Switches/chr/parent (median library) excluding mapped points, and excluding mapped points + replicated blocks (boundaries
   widened by the neighbouring marker gap), grape-v1 and maize, held-out (10 plants) and discovery.
"""
import bisect
from pathlib import Path
import numpy as np, pandas as pd

G = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape")
B2 = G / "pilot1_batch2"; O = G / "model_eval"
K = 61; A, B = "Vvini-F235", "Vpias-DVIT2027"; PARENTS = (A, B)
MAXLEN, TOL, MINP, FLANK, NCTRL = 30, 3, 3, 3, 30
REPL_MIN = 0.5            # replicated: held-out flip share >= 0.5 and >= 3x the control rate
MODELS = {"grape-v1": O / "grape-v1/pilot1/real/parents4", "maize": O / "maize/pilot1/real/parents4"}
rng = np.random.default_rng(20261215)

S = pd.read_csv(B2 / "phase_split.tsv", sep="\t")
one = S[~S.name.isin(["T20_18_H04", "T20_19_C05"])]            # one library per plant
disc = one[one.split == "discovery"].name.tolist(); held = one[one.split == "heldout"].name.tolist()
P = pd.read_csv(B2 / "phase_map.tsv", sep="\t")
z = np.load(B2 / "phase_raw.npz", allow_pickle=True); order = z["order"]
mk = pd.read_csv(G / "training_pilot/calibration/markers.tsv", sep="\t").reset_index()
mo = mk.iloc[order].reset_index(drop=True)                     # marker-order index space
mo["mid"] = (mo.start + mo.end) // 2
oi = np.empty(len(order), int); oi[order] = np.arange(len(order))   # marker 'index' -> position in mo
byc = {c: x.sort_values("start") for c, x in mk.groupby("chrom")}
chrom_rng = {c: (np.flatnonzero(mo.chrom == c).min(), np.flatnonzero(mo.chrom == c).max()) for c in mo.chrom.unique()}


def marker_of(ch, pos):                         # as phase_check.py / phase_correct.py
    x = byc.get(ch)
    if x is None:
        return -1
    s = x.start.to_numpy(); i = bisect.bisect_right(s, pos + 256) - 1
    for j in (i, i + 1, i - 1):
        if 0 <= j < len(x) and x.start.iloc[j] - 300 <= pos <= x.end.iloc[j] + 300:
            return int(x["index"].iloc[j])
    return -1


def at_point(p, ch, lo, hi):
    return bool(((P.parent == p) & (P.chrom == ch) & (P.left <= hi) & (P.right >= lo)).any())


def model_markers(d, lib):
    """per parent: array over mo of the model's haplotype call (1/2, 0 = none; majority over the marker's rows)"""
    c = pd.read_csv(Path(d) / lib / "calls.tsv", sep="\t")
    m = np.array([marker_of(ch, p) for ch, p in zip(c.contig, c.pos)])
    out = {}
    for p in PARENTS:
        f = np.where(c.parent1.str.startswith(p), c.parent1, np.where(c.parent2.str.startswith(p), c.parent2, ""))
        h = np.array([int(x[-1]) if x else 0 for x in f])
        v = np.zeros((len(mo), 3), int)
        ok = (m >= 0) & (h > 0)
        np.add.at(v, (oi[m[ok]], h[ok]), 1)
        out[p] = np.where(v[:, 1] + v[:, 2] == 0, 0, np.where(v[:, 1] >= v[:, 2], 1, 2))
    return out


def excursions(calls, p):
    """internal segments of parent p's model call: (chrom, first marker, last marker) in mo index, <= MAXLEN informative markers"""
    x = calls[p]; out = []
    for ch, (a, b) in chrom_rng.items():
        idx = np.arange(a, b + 1); idx = idx[x[idx] > 0]
        if len(idx) < 3:
            continue
        h = x[idx]; br = np.flatnonzero(h[1:] != h[:-1]) + 1; bounds = np.r_[0, br, len(h)]
        for k in range(1, len(bounds) - 2):
            s, e = bounds[k], bounds[k + 1]            # segment idx[s:e], switch in between idx[s-1],idx[s]; out idx[e-1],idx[e]
            if e - s > MAXLEN:
                continue
            lo1, hi1 = mo.mid[idx[s - 1]], mo.mid[idx[s]]; lo2, hi2 = mo.mid[idx[e - 1]], mo.mid[idx[e]]
            if at_point(p, ch, lo1, hi1) or at_point(p, ch, lo2, hi2):
                continue
            out.append((ch, int(idx[s]), int(idx[e - 1])))
    return out


def majority(v):
    v = v[v > 0]
    if not len(v):
        return 0
    n1, n2 = (v == 1).sum(), (v == 2).sum()
    return 0 if n1 == n2 else (1 if n1 > n2 else 2)


def flip_test(R, a, b):
    """R: per-marker calls (raw or model) of one plant/parent. Returns (flank, inside) calls or None if not testable."""
    ch = mo.chrom[a]; c0, c1 = chrom_rng[ch]
    left = [i for i in range(a - 1, c0 - 1, -1) if R[i] > 0][:FLANK]; right = [i for i in range(b + 1, c1 + 1) if R[i] > 0][:FLANK]
    if not left or not right:
        return None
    fl, fr = majority(R[left]), majority(R[right]); ins = majority(R[a:b + 1])
    if fl == 0 or fl != fr or ins == 0:
        return None
    return fl, ins


def rate(Rs, a, b):
    t = [flip_test(R, a, b) for R in Rs]; t = [x for x in t if x]
    if not t:
        return np.nan, 0, np.nan
    fl = np.array([x[0] for x in t]); ins = np.array([x[1] for x in t])
    return (fl != ins).mean(), len(t), max((ins == 1).mean(), (ins == 2).mean())


# ---- 1. candidate blocks from discovery grape-v1 calls
GV1 = {lib: model_markers(MODELS["grape-v1"], lib) for lib in disc + held}
MZ = {lib: model_markers(MODELS["maize"], lib) for lib in disc + held}
RAW = {lib: {p: z[f"{p}|{lib}"] for p in PARENTS} for lib in disc + held}
blocks = []
for p in PARENTS:
    ex = sorted([(ch, s, e, lib) for lib in disc for ch, s, e in excursions(GV1[lib], p)], key=lambda x: (x[0], x[1]))
    used = np.zeros(len(ex), bool)
    for i, (ch, s, e, lib) in enumerate(ex):
        if used[i]:
            continue
        mem = [j for j in range(i, len(ex)) if not used[j] and ex[j][0] == ch and abs(ex[j][1] - s) <= TOL and abs(ex[j][2] - e) <= TOL]
        used[mem] = True
        libs = {ex[j][3] for j in mem}
        if len(libs) >= MINP:
            bs = int(np.median([ex[j][1] for j in mem])); be = int(np.median([ex[j][2] for j in mem]))
            blocks.append(dict(parent=p, chrom=ch, a=bs, b=be, start=int(mo.start[bs]), end=int(mo.end[be]), markers=be - bs + 1,
                               n_disc_plants=len(libs), n_disc_excursions=len(mem)))
Bk = pd.DataFrame(blocks)
n_exc = {p: sum(len(excursions(GV1[l], p)) for l in disc) for p in PARENTS}
print(f"discovery grape-v1 excursions (<= {MAXLEN} markers, not at mapped points): {n_exc}; candidate blocks (>= {MINP} plants, "
      f"start/end +-{TOL} markers): {len(Bk)}")

# ---- 2. reads-only replication (held-out) vs controls; model calls at the blocks
occupied = {p: np.zeros(len(mo), bool) for p in PARENTS}
for r in Bk.itertuples():
    occupied[r.parent][r.a:r.b + 1] = True
for r in P.itertuples():
    m = (mo.chrom == r.chrom) & (mo.mid >= r.left - 2e5) & (mo.mid <= r.right + 2e5)
    occupied[r.parent][m.to_numpy()] = True
rows = []
for r in Bk.itertuples():
    out = r._asdict(); out.pop("Index")
    for split, libs in (("disc", disc), ("held", held)):
        f, n, const = rate([RAW[l][r.parent] for l in libs], r.a, r.b)
        out[f"raw_flip_{split}"], out[f"raw_n_{split}"], out[f"raw_const_label_{split}"] = f, n, const
        for mname, D in (("v1", GV1), ("maize", MZ)):
            out[f"{mname}_exc_{split}"] = rate([D[l][r.parent] for l in libs], r.a, r.b)[0]
    c0, c1 = chrom_rng[r.chrom]; L = r.b - r.a; ctrl = []
    for _ in range(200):
        a = int(rng.integers(c0 + FLANK, max(c0 + FLANK + 1, c1 - L - FLANK)))
        if occupied[r.parent][a:a + L + 1].any():
            continue
        ctrl.append(rate([RAW[l][r.parent] for l in held], a, a + L)[0])
        if len(ctrl) >= NCTRL:
            break
    out["raw_flip_held_control"] = np.nanmean(ctrl) if ctrl else np.nan
    out["n_control"] = len(ctrl)
    rows.append(out)
Bk = pd.DataFrame(rows)

# ---- 3. marker features from the read matrices (all real libraries)
feat = {p: dict(reads=np.zeros(len(mo)), rows=np.zeros(len(mo)), inf=np.zeros(len(mo)), tie=np.zeros(len(mo)), noanc=np.zeros(len(mo)))
        for p in PARENTS}
for _, s in S.iterrows():
    src = (B2 / s.src).resolve()
    gam = [l.rstrip("\n").split("\t") for l in open(src / "reads.npy.gametes.tsv")][1:]
    nm = [g[1] for g in gam]
    a = np.load(src / "reads.npy"); b = pd.read_csv(src / "reads.npy.bins.tsv", sep="\t")
    mm = np.array([marker_of(c, q * 256) for c, q in zip(b.contig, b.bin)]); ok = mm >= 0; mi = oi[mm[ok]]
    cnt = a[ok, :K].max(1); t = a[ok, K:2 * K]; dist = a[ok, 2 * K:3 * K]
    for p in PARENTS:
        i1, i2 = nm.index(p + "-hap1"), nm.index(p + "-hap2")
        anyp = (t[:, i1] == 1) | (t[:, i2] == 1)
        F = feat[p]
        np.add.at(F["reads"], mi, cnt); np.add.at(F["rows"], mi, 1)
        np.add.at(F["inf"], mi, cnt * (anyp & (t[:, i1] != t[:, i2])))
        np.add.at(F["tie"], mi, cnt * ((t[:, i1] == 1) & (t[:, i2] == 1)))
        np.add.at(F["noanc"], mi, ((dist[:, i1] < 0) | (dist[:, i2] < 0)))
nlib = len(S)
for p in PARENTS:
    F = feat[p]
    F["tie_share"] = F["tie"] / np.maximum(F["tie"] + F["inf"], 1)
    F["noanc_share"] = F["noanc"] / np.maximum(F["rows"], 1)
    F["reads"] /= nlib; F["rows"] /= nlib
raw_inf = {p: np.mean([z[f"{p}|{n}"] > 0 for n in S.name], 0) for p in PARENTS}
fc = ["raw_informative", "reads_per_lib", "rows_per_lib", "tie_share", "no_anchor_share"]
for i, r in Bk.iterrows():
    F = feat[r.parent]; sl = slice(r.a, r.b + 1)
    Bk.loc[i, fc] = [raw_inf[r.parent][sl].mean(), F["reads"][sl].mean(), F["rows"][sl].mean(), F["tie_share"][sl].mean(), F["noanc_share"][sl].mean()]
    c0, c1 = chrom_rng[r.chrom]
    Bk.loc[i, "chrom_end_dist_markers"] = min(r.a - c0, c1 - r.b)
gen = {p: dict(raw_informative=raw_inf[p].mean(), reads_per_lib=feat[p]["reads"].mean(), rows_per_lib=feat[p]["rows"].mean(),
               tie_share=feat[p]["tie_share"].mean(), no_anchor_share=feat[p]["noanc_share"].mean()) for p in PARENTS}   # means over markers
Bk["replicated"] = (Bk.raw_flip_held >= REPL_MIN) & (Bk.raw_flip_held >= 3 * Bk.raw_flip_held_control) & (Bk.raw_n_held >= 4)

# ---- 4. switches excluding mapped points (+ replicated blocks)
def sw_excl(D, libs, blk):
    per = []
    for lib in libs:
        n0 = n1 = 0
        for p in PARENTS:
            x = D[lib][p]
            bb = blk[blk.parent == p]
            for ch, (a, b) in chrom_rng.items():
                idx = np.arange(a, b + 1); idx = idx[x[idx] > 0]
                for k in np.flatnonzero(x[idx][1:] != x[idx][:-1]):
                    i, j = idx[k], idx[k + 1]
                    if at_point(p, ch, mo.mid[i], mo.mid[j]):
                        continue
                    n0 += 1
                    hit = ((bb.chrom == ch) & (((bb.a >= i - 1) & (bb.a <= j + 1)) | ((bb.b >= i - 1) & (bb.b <= j + 1)))).any()
                    n1 += not hit
        per.append((n0 / 38, n1 / 38))
    per = np.array(per)
    return np.median(per[:, 0]), np.median(per[:, 1])


rep = Bk[Bk.replicated]
sw_rows = []
for split, libs in (("heldout", held), ("discovery", disc)):
    for mname, D in (("grape-v1", GV1), ("maize", MZ)):
        a, b = sw_excl(D, libs, rep)
        sw_rows.append(dict(split=split, model=mname, plants=len(libs), excl_mapped=a, excl_mapped_and_blocks=b))
SW = pd.DataFrame(sw_rows)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
show = ["parent", "chrom", "start", "end", "markers", "n_disc_plants", "raw_flip_disc", "raw_flip_held", "raw_n_held", "raw_flip_held_control",
        "raw_const_label_held", "v1_exc_held", "maize_exc_held", "replicated"]
print(Bk[show].round(2).to_string(index=False))
print("\nblock-level means vs genome (per parent):")
for p in PARENTS:
    x = Bk[Bk.parent == p]
    print(f"  {p}: blocks {len(x)} (replicated {int(x.replicated.sum())}); " + "; ".join(
        f"{k} blocks {x[k].mean():.3f} vs genome {gen[p][k]:.3f}" for k in fc) + f"; chrom-end distance (markers) median {x.chrom_end_dist_markers.median():.0f}")
for lab, x in (("replicated", Bk[Bk.replicated]), ("not replicated", Bk[~Bk.replicated])):
    if len(x):
        print(f"  {lab}: n={len(x)} raw flip held {x.raw_flip_held.mean():.2f} control {x.raw_flip_held_control.mean():.2f} const-label "
              f"{x.raw_const_label_held.mean():.2f}; grape-v1 excursion {x.v1_exc_held.mean():.2f} maize {x.maize_exc_held.mean():.2f}; "
              + "; ".join(f"{k} {x[k].mean():.3f}" for k in fc))
print("\nswitches/chr/parent (median library):"); print(SW.round(2).to_string(index=False))
cols = ["chrom", "start", "end", "parent", "markers", "n_disc_plants", "n_disc_excursions", "raw_flip_disc", "raw_n_disc", "raw_flip_held",
        "raw_n_held", "raw_flip_held_control", "n_control", "raw_const_label_held", "v1_exc_held", "maize_exc_held", "v1_exc_disc",
        "maize_exc_disc"] + fc + ["chrom_end_dist_markers", "replicated"]
Bk[cols].round(3).to_csv(B2 / "phase_blocks_candidates.tsv", sep="\t", index=False)
SW.round(3).to_csv(O / "phase_blocks_switches.tsv", sep="\t", index=False)

# ---- 5. every discovery excursion: inside a replicated block? own-plant reads-only flip test vs same-plant controls;
# overlap with the short flipped blocks already listed in candidate_assembly_phase_errors.tsv (left alone by phase_correct.py)
known = pd.read_csv(B2 / "candidate_assembly_phase_errors.tsv", sep="\t"); known = known[known.kind == "short flipped block"]
Bk["in_known_flipped_block"] = [bool(((known.parent == r.parent) & (known.chrom == r.chrom) & (known.start <= r.end) & (known.end >= r.start)).any())
                                for r in Bk.itertuples()]
ex_rows = []
for p in PARENTS:
    rb = rep[rep.parent == p]
    for lib in disc:
        R = RAW[lib][p]
        for ch, a, b in excursions(GV1[lib], p):
            inblk = bool(((rb.chrom == ch) & (rb.a <= b + TOL) & (rb.b >= a - TOL)).any())
            t = flip_test(R, a, b)
            c0, c1 = chrom_rng[ch]; L = b - a; cs = []
            for _ in range(60):
                x = int(rng.integers(c0 + FLANK, max(c0 + FLANK + 1, c1 - L - FLANK)))
                if occupied[p][x:x + L + 1].any():
                    continue
                tc = flip_test(R, x, x + L)
                if tc:
                    cs.append(tc[0] != tc[1])
                if len(cs) >= 20:
                    break
            kn = bool(((known.parent == p) & (known.chrom == ch) & (known.start <= mo.end[b]) & (known.end >= mo.start[a])).any())
            ex_rows.append(dict(parent=p, lib=lib, chrom=ch, start=int(mo.start[a]), end=int(mo.end[b]), in_rep_block=inblk, in_known_block=kn, testable=t is not None, raw_flip=(t[0] != t[1]) if t else np.nan,
                                ctrl_flip=np.mean(cs) if cs else np.nan, markers=L + 1))
EX = pd.DataFrame(ex_rows)
print("\ndiscovery grape-v1 excursions (<= %d markers, not at mapped points):" % MAXLEN)
print(EX.groupby("in_rep_block").agg(n=("lib", "size"), testable=("testable", "mean"), own_reads_flip=("raw_flip", "mean"),
      control_flip=("ctrl_flip", "mean"), median_markers=("markers", "median")).round(3).to_string())
print(EX.groupby(["in_rep_block", "in_known_block"]).agg(n=("lib", "size"), own_reads_flip=("raw_flip", "mean"),
      control_flip=("ctrl_flip", "mean")).round(3).to_string())
nb = EX[~EX.in_rep_block & ~EX.in_known_block & (EX.raw_flip == 1)]
print(f"read-supported excursions outside any block: {len(nb)} in {nb.lib.nunique()} plants; per plant median {nb.groupby('lib').size().median():.0f}, "
      f"max {nb.groupby('lib').size().max()}; top plants {nb.groupby('lib').size().sort_values().tail(4).to_dict()}")
print("candidate blocks overlapping a known 'short flipped block' (candidate_assembly_phase_errors.tsv):",
      Bk.groupby("replicated").in_known_flipped_block.agg(["sum", "size"]).to_dict("index"))
Bk[cols + ["in_known_flipped_block"]].round(3).to_csv(B2 / "phase_blocks_candidates.tsv", sep="\t", index=False)
EX.to_csv(O / "phase_blocks_excursions_discovery.tsv", sep="\t", index=False)

# switches also excluding the earlier short flipped blocks (found on all 30 plants, so NOT a clean held-out exclusion)
kb = []
for r in known.itertuples():
    m = np.flatnonzero((mo.chrom == r.chrom).to_numpy() & (mo.end >= r.start).to_numpy() & (mo.start <= r.end).to_numpy())
    if len(m):
        kb.append(dict(parent=r.parent, chrom=r.chrom, a=int(m.min()), b=int(m.max())))
both = pd.concat([rep[["parent", "chrom", "a", "b"]], pd.DataFrame(kb)], ignore_index=True)
for split, libs in (("heldout", held), ("discovery", disc)):
    for mname, D in (("grape-v1", GV1), ("maize", MZ)):
        SW.loc[(SW.split == split) & (SW.model == mname), "excl_mapped_blocks_and_known"] = sw_excl(D, libs, both)[1]
print("\nswitches/chr/parent (median library), + known short flipped blocks:"); print(SW.round(2).to_string(index=False))
SW.round(3).to_csv(O / "phase_blocks_switches.tsv", sep="\t", index=False)
