"""Simulate rhAmpSeq amplicon reads for a diploid grape individual with a known founder-haplotype mosaic.

Library use (sim_individual) and a CLI for one individual:
  simulate_grape.py --calib CALIB_DIR --out OUT_DIR --seed N [--cross f1 --parents A,B] [--params params.json]

Inputs (the colleague's pilot calibration, read-only):
  amplicons.fa        each marker's sequence in each founder haplotype, named m<marker>:g<founder>
  markers.tsv         marker, chrom, start, end (PN40024-T2T coordinates)
  founders.tsv        index, founder (same order as refmap's gametes.tsv)
  chromosomes.tsv     chrom, length
  depth_profiles.npz  depth / minor [512 real samples x 2144 markers], samples

Outputs in OUT_DIR:
  reads.fa            reads named m<marker>:g<template founder>:<kind>:<idx>, kind is a combination of
                      a/b  read from the individual's hap A / hap B template
                      h    contamination / index hop: template of a random founder at the same marker
                      c    PCR chimera between the individual's two templates
                      p    template carries the individual's private variant (sample differs from the assembly)
                      r    the haplotype's template at this marker was replaced by another founder's (replace_rate)
                      s    one or more sequencing errors (substitutions or 1-bp indels)
                      o    off-target read (not used by default)
  truth.bed           chrom start end hapA hapB (founder names), one line per constant segment
  marker_truth.tsv    per marker: hapA hapB depth reads_A reads_B reads_hop reads_chim reads_err private_A private_B
  sim.json            the individual's spec and summary

Genetics: each parent contributes one gamete per chromosome, crossovers Poisson with mean
length_Mb * cm_per_mb / 100, positions uniform, no interference. Cross types:
  f1        A x B                         (two different accessions)
  bc        (A x B) x A  or  (A x B) x B  (F1 backcrossed to one of its parents' accessions)
  threeway  (A x B) x C
  self      A x A
An accession is its hap1/hap2 pair; the reference PN40024-T2T is a homozygous accession.
"""
import argparse, json, gzip
from pathlib import Path
import numpy as np, pandas as pd

REF = "PN40024-T2T"
DEFAULT_PARAMS = dict(
    cm_per_mb=3.0,
    # depth: target total reads per individual; the per-marker shape comes from a real depth profile
    total_reads=None,            # None = keep the profile's own total (times depth_scale)
    depth_scale=1.0,
    # allele balance: per (marker, founder) amplification efficiency (global table), per-sample beta noise
    eff_sigma=0.35, eff_dropout=0.04, eff_dropout_factor=0.03, balance_kappa=60.0,
    # sequencing errors: per-base substitution rate with gamma per-read heterogeneity (shape)
    base_error=0.001, error_shape=1e9, indel_error=0.0,
    # contamination / index hopping: share of reads from a random founder's template at the same marker
    hop_rate=0.001,
    # PCR chimeras between the individual's two haplotype templates
    chimera_rate=0.0,
    # private variants: per individual haplotype and marker, probability the template carries one new SNP
    private_rate=0.0,
    # allele replacement: per individual haplotype and marker, probability the haplotype's amplicon is another
    # founder's (different) template there (assembly/phasing error, gene conversion, short non-founder segment)
    replace_rate=0.0,
    # PCR jackpot errors: per marker and template, Poisson(pcr_events) early-cycle substitutions, each copied
    # into a fraction 2^-U (U ~ uniform[1, pcr_max_cycle]) of that template's reads
    pcr_events=0.0, pcr_max_cycle=8.0,
    revcomp=False,
)

COMP = np.frombuffer(bytes.maketrans(b"ACGTN", b"TGCAN"), dtype=np.uint8)
BASES = np.frombuffer(b"ACGT", dtype=np.uint8)


class Calib:
    def __init__(self, d, min_profile_reads=20000, min_profile_markers=1500):
        d = Path(d)
        self.markers = pd.read_csv(d / "markers.tsv", sep="\t")
        self.founders = pd.read_csv(d / "founders.tsv", sep="\t").sort_values("index").founder.tolist()
        self.F = len(self.founders)
        self.ref_idx = self.founders.index(REF)
        ch = pd.read_csv(d / "chromosomes.tsv", sep="\t")
        self.chrom_len = dict(zip(ch.chrom, ch.length))
        self.chroms = ch.chrom.tolist()
        M = len(self.markers)
        self.M = M
        self.tmpl = [[None] * self.F for _ in range(M)]
        name = None
        with open(d / "amplicons.fa") as fh:
            for line in fh:
                if line[0] == ">":
                    name = line[1:].split()[0]
                else:
                    m, g = name.split(":")
                    self.tmpl[int(m[1:])][int(g[1:])] = np.frombuffer(line.strip().upper().encode(), dtype=np.uint8)
        z = np.load(d / "depth_profiles.npz")
        depth, minor, samples = z["depth"], z["minor"], z["samples"]
        tot, nz = depth.sum(1), (depth > 0).sum(1)
        keep = (tot >= min_profile_reads) & (nz >= min_profile_markers)
        self.profile_depth = depth[keep]
        self.profile_minor = minor[keep]
        self.profile_names = samples[keep]
        self.n_profiles_all = len(depth)
        self.mid = ((self.markers.start + self.markers.end) // 2).to_numpy()
        self.mchrom = self.markers.chrom.to_numpy()
        accs = sorted({f.rsplit("-hap", 1)[0] for f in self.founders if f != REF})
        self.accessions = accs                                 # 30 accessions with hap1/hap2
        self.acc_haps = {a: (self.founders.index(a + "-hap1"), self.founders.index(a + "-hap2")) for a in accs}
        self.acc_haps[REF] = (self.ref_idx, self.ref_idx)
        # templates per marker that exist (for contamination draws)
        self.avail = [np.array([g for g in range(self.F) if self.tmpl[m][g] is not None]) for m in range(M)]

    def efficiency(self, p, seed=12345):
        """Global per (marker, founder) amplification efficiency: the same founder allele at the same marker
        amplifies equally well in every individual (primer-site variants -> founder-specific dropout)."""
        rng = np.random.default_rng(seed)
        e = np.exp(rng.normal(0, p["eff_sigma"], size=(self.M, self.F)))
        drop = rng.random((self.M, self.F)) < p["eff_dropout"]
        e[drop] *= p["eff_dropout_factor"]
        return e


# --------------------------------------------------------------------------------------------- genetics
def whole(f):
    return {None: f}


def meiosis(h1, h2, calib, rng, cm_per_mb):
    """h1/h2: dict chrom -> list of (start, end, founder); returns a recombinant gamete of the same form.
    The two parental haplotypes are cut at Poisson crossovers and alternated."""
    out, nxo = {}, 0
    for c in calib.chroms:
        L = calib.chrom_len[c]
        k = rng.poisson(L / 1e6 * cm_per_mb / 100.0)
        nxo += k
        cuts = np.sort(rng.integers(1, L, size=k)) if k else np.array([], dtype=np.int64)
        bounds = [0] + cuts.tolist() + [L]
        cur = int(rng.integers(2))
        segs = []
        for i in range(len(bounds) - 1):
            src = (h1, h2)[cur][c]
            for s, e, f in src:
                lo, hi = max(s, bounds[i]), min(e, bounds[i + 1])
                if lo < hi:
                    segs.append([lo, hi, f])
            cur ^= 1
        merged = []
        for s in segs:
            if merged and merged[-1][2] == s[2] and merged[-1][1] == s[0]:
                merged[-1][1] = s[1]
            else:
                merged.append(s)
        out[c] = [tuple(x) for x in merged]
    return out, nxo


def acc_haps(calib, acc):
    a, b = calib.acc_haps[acc]
    return ({c: [(0, calib.chrom_len[c], a)] for c in calib.chroms},
            {c: [(0, calib.chrom_len[c], b)] for c in calib.chroms})


def make_individual(calib, cross, parents, rng, cm_per_mb):
    """Returns (hapA, hapB, n_crossovers). parents: list of accession names (2 or 3)."""
    xo = 0
    def gam(h):
        nonlocal xo
        g, k = meiosis(h[0], h[1], calib, rng, cm_per_mb); xo += k
        return g
    A = acc_haps(calib, parents[0])
    B = acc_haps(calib, parents[1]) if len(parents) > 1 else A
    if cross == "f1":
        ha, hb = gam(A), gam(B)
    elif cross == "self":
        ha, hb = gam(A), gam(A)
    elif cross == "bc":
        F1 = (gam(A), gam(B))
        rec = A if parents[2] == parents[0] else B
        ha, hb = gam(F1), gam(rec)
    elif cross == "threeway":
        F1 = (gam(A), gam(B))
        ha, hb = gam(F1), gam(acc_haps(calib, parents[2]))
    else:
        raise ValueError(cross)
    return ha, hb, xo


def founder_at(hap, chrom, pos):
    for s, e, f in hap[chrom]:
        if s <= pos < e:
            return f
    return hap[chrom][-1][2]


def truth_bed(calib, ha, hb):
    lines = []
    for c in calib.chroms:
        cuts = sorted({s for s, _, _ in ha[c]} | {s for s, _, _ in hb[c]} | {calib.chrom_len[c]})
        prev = None
        for s, e in zip(cuts[:-1], cuts[1:]):
            fa, fb = founder_at(ha, c, s), founder_at(hb, c, s)
            if prev and prev[3] == fa and prev[4] == fb:
                prev[2] = e
            else:
                prev = [c, s, e, fa, fb]
                lines.append(prev)
    return [(c, s, e, calib.founders[a], calib.founders[b]) for c, s, e, a, b in lines]


# --------------------------------------------------------------------------------------------- reads
def add_subs(reads, lens, rate_per_read, rng):
    """In-place substitutions: Poisson(rate_i * len_i) errors per read at uniform positions."""
    n_err = rng.poisson(rate_per_read * lens)
    has = n_err > 0
    if not has.any():
        return has
    ridx = np.repeat(np.arange(len(lens)), n_err)
    pos = (rng.random(len(ridx)) * lens[ridx]).astype(np.int64)
    old = reads[ridx, pos]
    shift = rng.integers(1, 4, size=len(ridx))
    code = np.searchsorted(BASES, old)
    code = np.where(np.isin(old, BASES), code, 0)
    reads[ridx, pos] = BASES[(code + shift) % 4]
    return has


def sim_reads(calib, eff, p, ha, hb, depth, minor, rng):
    """Yields (marker, template founder, kind, seq bytes) records and per-marker truth rows."""
    recs, mrows = [], []
    for m in range(calib.M):
        c, pos = calib.mchrom[m], calib.mid[m]
        fa, fb = founder_at(ha, c, pos), founder_at(hb, c, pos)
        d = int(depth[m])
        ta, tb = calib.tmpl[m][fa], calib.tmpl[m][fb]
        repl = [False, False]
        if p["replace_rate"] > 0:
            for j in range(2):
                t = (ta, tb)[j]
                if t is not None and rng.random() < p["replace_rate"]:
                    cand = [g for g in calib.avail[m] if not np.array_equal(calib.tmpl[m][g], t)]
                    if cand:
                        t2 = calib.tmpl[m][int(rng.choice(cand))]
                        if j == 0: ta = t2
                        else: tb = t2
                        repl[j] = True
        priv = [None, None]
        for j, t in enumerate((ta, tb)):
            if t is not None and p["private_rate"] > 0 and rng.random() < p["private_rate"]:
                t2 = t.copy(); i = int(rng.integers(len(t2)))
                t2[i] = BASES[(np.searchsorted(BASES, t2[i]) + rng.integers(1, 4)) % 4] if t2[i] in BASES else BASES[0]
                priv[j] = t2
        TA = priv[0] if priv[0] is not None else ta
        TB = priv[1] if priv[1] is not None else tb
        row = dict(marker=calib.markers.marker[m], hapA=calib.founders[fa], hapB=calib.founders[fb], depth=d,
                   reads_A=0, reads_B=0, reads_hop=0, reads_chim=0, reads_err=0,
                   private_A=int(priv[0] is not None), private_B=int(priv[1] is not None),
                   replaced_A=int(repl[0]), replaced_B=int(repl[1]))
        if d <= 0 or (TA is None and TB is None):
            mrows.append(row); continue
        ea = eff[m, fa] if TA is not None else 0.0
        eb = eff[m, fb] if TB is not None else 0.0
        if ea + eb <= 0:
            mrows.append(row); continue
        pa = ea / (ea + eb)
        if 0 < pa < 1:
            k = p["balance_kappa"]
            pa = rng.beta(pa * k, (1 - pa) * k)
        nh = rng.binomial(d, p["hop_rate"]) if p["hop_rate"] > 0 else 0
        nrest = d - nh
        nc = rng.binomial(nrest, p["chimera_rate"]) if (p["chimera_rate"] > 0 and TA is not None and TB is not None) else 0
        nab = nrest - nc
        na = rng.binomial(nab, pa)
        nb = nab - na
        seqs, kinds, gs = [], [], []
        if na: seqs += [TA] * na; kinds += ["a" + ("p" if priv[0] is not None else "") + ("r" if repl[0] else "")] * na; gs += [fa] * na
        if nb: seqs += [TB] * nb; kinds += ["b" + ("p" if priv[1] is not None else "") + ("r" if repl[1] else "")] * nb; gs += [fb] * nb
        for _ in range(nc):
            first, second = (TA, TB) if rng.random() < 0.5 else (TB, TA)
            L = min(len(first), len(second))
            bp = int(rng.integers(1, L)) if L > 1 else 1
            frac = bp / len(first)
            bp2 = int(round(frac * len(second)))
            seqs.append(np.concatenate([first[:bp], second[bp2:]])); kinds.append("c"); gs.append(fa)
        if nh:
            av = calib.avail[m]
            hf = rng.choice(av, size=nh)
            for g in hf:
                seqs.append(calib.tmpl[m][g]); kinds.append("h"); gs.append(int(g))
        n = len(seqs)
        lens = np.array([len(s) for s in seqs], dtype=np.int64)
        Lmax = int(lens.max())
        R = np.full((n, Lmax + 1), ord("N"), dtype=np.uint8)
        for i, s in enumerate(seqs):
            R[i, :len(s)] = s
        if p["error_shape"] >= 1e8:
            rate = np.full(n, p["base_error"])
        else:
            rate = rng.gamma(p["error_shape"], p["base_error"] / p["error_shape"], size=n)
        err = add_subs(R, lens, rate, rng)
        if p["pcr_events"] > 0:
            tmpl_of = np.array([0 if k[0] == "a" else (1 if k[0] == "b" else 2) for k in kinds])
            for j in (0, 1):
                idx = np.flatnonzero(tmpl_of == j)
                if len(idx) == 0:
                    continue
                for _ in range(rng.poisson(p["pcr_events"])):
                    f = 2.0 ** (-rng.uniform(1.0, p["pcr_max_cycle"]))
                    hit = idx[rng.random(len(idx)) < f]
                    if len(hit) == 0:
                        continue
                    pos = int(rng.integers(int(lens[hit].min())))
                    old_b = R[hit[0], pos]
                    nb_ = BASES[(np.searchsorted(BASES, old_b) + rng.integers(1, 4)) % 4] if old_b in BASES else BASES[0]
                    R[hit, pos] = nb_
                    err[hit] = True
        out_seqs = [R[i, :lens[i]] for i in range(n)]
        if p["indel_error"] > 0:
            ni = rng.random(n) < p["indel_error"] * lens
            for i in np.flatnonzero(ni):
                s = out_seqs[i]; j = int(rng.integers(1, len(s) - 1))
                out_seqs[i] = np.concatenate([s[:j], s[j + 1:]]) if rng.random() < 0.5 else \
                    np.concatenate([s[:j], BASES[rng.integers(4):][:1], s[j:]])
            err = err | ni
        for i in range(n):
            s = out_seqs[i]
            if p["revcomp"] and rng.random() < 0.5:
                s = COMP[s[::-1]]
            k = kinds[i] + ("s" if err[i] else "")
            recs.append((m, gs[i], k, s.tobytes()))
        row["reads_A"], row["reads_B"], row["reads_hop"], row["reads_chim"], row["reads_err"] = na, nb, nh, nc, int(err.sum())
        mrows.append(row)
    return recs, mrows


def profile_depth(calib, p, prof_idx, rng):
    base = calib.profile_depth[prof_idx].astype(np.float64)
    if p.get("total_reads"):
        tot = int(p["total_reads"])
        return rng.multinomial(tot, base / base.sum())
    if p.get("depth_scale", 1.0) != 1.0:
        return rng.poisson(base * p["depth_scale"])
    return base.astype(np.int64)


def sim_individual(calib, eff, spec, params, out_dir, write_reads=True):
    """spec: dict(sample, seed, cross, parents[list], profile[int]). Writes reads.fa, truth.bed, marker_truth.tsv."""
    p = dict(DEFAULT_PARAMS); p.update(params)
    rng = np.random.default_rng(spec["seed"])
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ha, hb, nxo = make_individual(calib, spec["cross"], spec["parents"], rng, p["cm_per_mb"])
    bed = truth_bed(calib, ha, hb)
    with open(out / "truth.bed", "w") as fh:
        for r in bed:
            fh.write("\t".join(map(str, r)) + "\n")
    depth = profile_depth(calib, p, spec["profile"], rng)
    minor = calib.profile_minor[spec["profile"]]
    recs, mrows = sim_reads(calib, eff, p, ha, hb, depth, minor, rng)
    pd.DataFrame(mrows).to_csv(out / "marker_truth.tsv", sep="\t", index=False)
    if write_reads:
        with open(out / "reads.fa", "wb") as fh:
            buf = []
            for i, (m, g, k, s) in enumerate(recs):
                buf.append(b">m%d:g%d:%s:%d\n%s\n" % (m, g, k.encode(), i, s))
                if len(buf) >= 100000:
                    fh.write(b"".join(buf)); buf = []
            fh.write(b"".join(buf))
    kinds = pd.Series([r[2] for r in recs], dtype=str)
    summ = dict(spec, n_reads=len(recs), crossovers=nxo, segments=len(bed),
                profile_name=str(calib.profile_names[spec["profile"]]),
                kind_counts={k: int(v) for k, v in kinds.str.replace("s", "", regex=False).value_counts().items()},
                reads_with_seq_error=int(kinds.str.contains("s").sum()), params=p)
    with open(out / "sim.json", "w") as fh:
        json.dump(summ, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cross", default="f1"); ap.add_argument("--parents", required=True)
    ap.add_argument("--profile", type=int, default=None)
    ap.add_argument("--params", default=None, help="JSON file of parameter overrides")
    a = ap.parse_args()
    calib = Calib(a.calib)
    params = json.load(open(a.params)) if a.params else {}
    p = dict(DEFAULT_PARAMS); p.update(params)
    eff = calib.efficiency(p)
    rng = np.random.default_rng(a.seed + 7)
    prof = a.profile if a.profile is not None else int(rng.integers(len(calib.profile_depth)))
    s = sim_individual(calib, eff, dict(sample=Path(a.out).name, seed=a.seed, cross=a.cross,
                                        parents=a.parents.split(","), profile=prof), params, a.out)
    print(json.dumps({k: v for k, v in s.items() if k != "params"}))


if __name__ == "__main__":
    main()
