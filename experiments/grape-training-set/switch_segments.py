"""Where do a model's extra parents-only switches on the real F2-35 x DVIT2027 progeny come from?
Uses existing parents-only calls (<eval>/real/parents4/<lib>/calls.tsv) and the decode inputs (pilot1_batch2/real/parents4/<lib>:
windowed.npy = per-row ternary read evidence for the 4 parental haplotypes F235 h1,h2 / DVIT h1,h2, map.tsv).
  switch_segments.py SPLIT NAME=DIR [NAME=DIR ...]
Per model, over the SPLIT plants (phase_split.tsv), per parent: segments = runs of the same parental haplotype along a
chromosome (calls sorted as phase_switch_check.py). Internal segments (switch on both sides) by length in markers (distinct
256-bp bins); flicker = internal segment of <=2 markers whose two neighbours carry the other haplotype. A switch is at a mapped
phase point if its interval overlaps one (phase_map.tsv). Recurrence: share of non-phase switches whose interval is called in
>=3 plants. Evidence: informative rows (the parent's two haplotypes differ in ternary state) inside each internal segment that
favour the called haplotype vs the other; and reads per marker at non-phase switch flanks vs all markers."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
B2 = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/pilot1_batch2")
PAR = {"Vvini-F235": (0, 1), "Vpias-DVIT2027": (2, 3)}
P = pd.read_csv(B2 / "phase_map.tsv", sep="\t")
S = pd.read_csv(B2 / "phase_split.tsv", sep="\t")
split = sys.argv[1]
libs = [n for n in S[S.split == split].name if n not in ("T20_18_H04", "T20_19_C05")]
TERN = {}
for lib in libs:
    d = B2 / "real" / "parents4" / lib
    w = np.load(d / "windowed.npy"); m = pd.read_csv(d / "map.tsv", sep="\t")
    n = 4
    flat = w.reshape(-1, w.shape[-1])
    m = m[m.use == 1]
    TERN[lib] = pd.DataFrame(flat[m.row.to_numpy(), :n], index=m.src_row.to_numpy())


def analyse(name, d):
    segs, sws, depth_all, depth_sw = [], [], [], []
    for lib in libs:
        f = Path(d) / lib / "calls.tsv"
        if not f.exists():
            continue
        c = pd.read_csv(f, sep="\t").sort_values(["contig", "pos", "src_row"])
        tern = TERN[lib].loc[c.src_row].to_numpy()
        reads_per_marker = c.groupby(["contig", "pos"]).size()
        depth_all += list(reads_per_marker.values)
        for p, (i1, i2) in PAR.items():
            hap = np.where(c.parent1.str.startswith(p), c.parent1, np.where(c.parent2.str.startswith(p), c.parent2, ""))
            keep = hap != ""
            x = c[keep].assign(h=hap[keep]); t = tern[keep]
            inf = t[:, i1] != t[:, i2]
            fav1 = t[:, i1] > t[:, i2]                       # row favours hap1 (higher ternary = better match)
            pts = P[P.parent == p]
            for ch, idx in x.groupby("contig").indices.items():
                h = x.h.to_numpy()[idx]; pos = x.pos.to_numpy()[idx]
                br = np.flatnonzero(h[1:] != h[:-1]) + 1
                bounds = np.r_[0, br, len(h)]
                for k in range(len(bounds) - 1):
                    a, b = bounds[k], bounds[k + 1]
                    internal = 0 < k < len(bounds) - 2
                    is1 = h[a].endswith("hap1")
                    ii = idx[a:b]
                    sup = int((inf[ii] & (fav1[ii] == is1)).sum()); opp = int((inf[ii] & (fav1[ii] != is1)).sum())
                    segs.append(dict(lib=lib, parent=p, internal=internal, markers=len(np.unique(pos[a:b])), rows=b - a,
                                     bp=int(pos[b - 1] - pos[a]), sup=sup, opp=opp))
                segk = np.searchsorted(bounds, np.arange(len(h)), side="right") - 1      # segment index per row
                for j in br:
                    lo, hi = pos[j - 1], pos[j]
                    # the shorter of the two segments this switch borders (the 'switched-to' excursion)
                    sa, sb = segk[j - 1], segk[j]
                    seg_ab = [(bounds[q], bounds[q + 1]) for q in (sa, sb)]
                    mk = [len(np.unique(pos[a:b])) for a, b in seg_ab]
                    a, b = seg_ab[int(np.argmin(mk))]
                    ii = idx[a:b]; is1 = h[a].endswith("hap1")
                    ssup = int((inf[ii] & (fav1[ii] == is1)).sum()); sopp = int((inf[ii] & (fav1[ii] != is1)).sum())
                    at = bool(((pts.chrom == ch) & (pts.left <= hi) & (pts.right >= lo)).any())
                    sws.append(dict(lib=lib, parent=p, ch=ch, mid=(lo + hi) / 2, key=(p, ch, lo, hi), at_pt=at, seg_markers=min(mk), seg_sup=ssup, seg_opp=sopp))
                    if not at:
                        for q in (lo, hi):
                            depth_sw.append(reads_per_marker.get((ch, q), 0))
    G = pd.DataFrame(segs); W = pd.DataFrame(sws)
    I = G[G.internal]
    nlib = G.lib.nunique()
    plants_per_key = W[~W.at_pt].groupby("key").lib.nunique()
    rec = W[~W.at_pt].key.map(plants_per_key)
    sh = I.markers <= 2
    out = dict(model=name, libs=nlib,
               sw_per_chr_par=len(W) / nlib / 38, sw_excl_phase=(~W.at_pt).sum() / nlib / 38,
               internal_segs=len(I), pct_internal_le2_markers=100 * sh.mean(), pct_internal_le5_markers=100 * (I.markers <= 5).mean(),
               median_internal_markers=I.markers.median(), median_internal_kb=I.bp.median() / 1e3,
               pct_nonphase_sw_recurrent_ge3=100 * (rec >= 3).mean(), pct_nonphase_sw_recurrent_ge5=100 * (rec >= 5).mean(),
               short_seg_sup=I[sh].sup.sum() / max(1, len(I[sh])), short_seg_opp=I[sh].opp.sum() / max(1, len(I[sh])),
               short_seg_pct_no_support=100 * (I[sh].sup == 0).mean(),
               long_seg_sup_frac=I[~sh].sup.sum() / max(1, (I[~sh].sup + I[~sh].opp).sum()),
               short_seg_sup_frac=I[sh].sup.sum() / max(1, (I[sh].sup + I[sh].opp).sum()),
               reads_per_marker_all=float(np.median(depth_all)), reads_per_marker_sw_flank=float(np.median(depth_sw)) if depth_sw else np.nan)
    return out, I, W


res = []; Ws = {}
for arg in sys.argv[2:]:
    name, d = arg.split("=", 1)
    o, I, W = analyse(name, d)
    res.append(o); Ws[name] = W
    print(f"{name}: internal segment length (markers) histogram:",
          dict(pd.cut(I.markers, [0, 1, 2, 5, 10, 20, 50, 1e9]).value_counts().sort_index().items()))
pd.set_option("display.width", 250)
print(pd.DataFrame(res).set_index("model").T.round(2).to_string())

# extra switches: non-phase switches of the first model with no switch of the LAST model (reference) for the same plant,
# parent and chromosome within 2 Mb; vs the first model's other (shared) non-phase switches
names = list(Ws); A, R = Ws[names[0]], Ws[names[-1]]
refpos = R.groupby(["lib", "parent", "ch"]).mid.apply(np.array).to_dict()
A = A[~A.at_pt].copy()
A["extra"] = [not (np.abs(refpos.get((r.lib, r.parent, r.ch), np.array([1e18])) - r.mid) <= 2e6).any() for r in A.itertuples()]
A["sup_frac"] = A.seg_sup / (A.seg_sup + A.seg_opp).clip(lower=1)
A["recur"] = A.key.map(A.groupby("key").lib.nunique())
print(f"\n{names[0]} non-phase switches vs {names[-1]} (within 2 Mb):")
print(A.groupby("extra").agg(n=("lib", "size"), per_chr_par=("lib", lambda x: len(x) / A.lib.nunique() / 38),
      seg_markers_median=("seg_markers", "median"), seg_le2_pct=("seg_markers", lambda x: 100 * (x <= 2).mean()),
      seg_le10_pct=("seg_markers", lambda x: 100 * (x <= 10).mean()),
      inf_rows_median=("seg_sup", lambda x: float(np.median(x + A.loc[x.index, "seg_opp"]))),
      sup_frac_median=("sup_frac", "median"), weak_sup_lt_0p6_pct=("sup_frac", lambda x: 100 * (x < 0.6).mean()),
      recur_ge3_pct=("recur", lambda x: 100 * (x >= 3).mean())).round(2).T.to_string())
# positional recurrence: other plants with an extra switch of the same parent within +-500 kb on the same chromosome
X = A[A.extra]
pos_by = X.groupby(["parent", "ch"])
def others(r, W):
    y = W[(W.parent == r.parent) & (W.ch == r.ch) & (W.lib != r.lib) & ((W.mid - r.mid).abs() <= 5e5)]
    return y.lib.nunique()
for lab, sub in (("extra", A[A.extra]), ("shared", A[~A.extra])):
    o = np.array([others(r, sub) for r in sub.itertuples()])
    print(f"{lab}: n={len(sub)}; other plants with a {lab} switch within 500 kb: median {np.median(o):.0f}, >=2 others {100 * (o >= 2).mean():.1f}%, >=4 others {100 * (o >= 4).mean():.1f}%")
# baseline: the same switches at uniformly random positions on their chromosome (span of the calls), 20 draws
rng = np.random.default_rng(0)
span = A.groupby("ch").mid.agg(["min", "max"])
for lab, sub in (("extra", A[A.extra]), ("shared", A[~A.extra])):
    f4 = []
    for _ in range(20):
        sh_ = sub.assign(mid=[rng.uniform(span.loc[c, "min"], span.loc[c, "max"]) for c in sub.ch])
        f4.append(np.mean([others(r, sh_) >= 4 for r in sh_.itertuples()]))
    print(f"{lab}: random-position baseline, >=4 other plants within 500 kb: {100 * np.mean(f4):.1f}%")
# distance of each switch to the nearest mapped phase point (same parent and chromosome)
def dist_pt(r):
    pts = P[(P.parent == r.parent) & (P.chrom == r.ch)]
    if not len(pts):
        return np.inf
    return float(np.min(np.maximum(0, np.maximum(pts.left - r.mid, r.mid - pts.right))))
for lab, sub in (("extra", A[A.extra]), ("shared", A[~A.extra])):
    dd = np.array([dist_pt(r) for r in sub.itertuples()])
    print(f"{lab}: distance to nearest mapped phase point: <1 Mb {100 * (dd < 1e6).mean():.1f}%, <3 Mb {100 * (dd < 3e6).mean():.1f}%, median {np.median(dd) / 1e6:.1f} Mb")
