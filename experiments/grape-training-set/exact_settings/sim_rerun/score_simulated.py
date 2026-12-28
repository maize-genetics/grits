"""Score GRITS founder calls on the two simulated grape rhAmpSeq test families against the simulator's truth.

Run:  SCORE_SETS=label=dir[,label=dir...] SCORE_OUT=outdir python -I score_simulated.py   (scoring unchanged from accuracy/)
Writes SCORE_OUT/{scores_per_sample,scores_by_family,crossovers_per_sample,
hp1_standins}.tsv. Reads only; nothing upstream is modified.

Unit of scoring = amplicon marker (2,144 markers, numbered as in training_pilot/calibration/markers.tsv, which is the
same order as the simulator's marker_truth.tsv rows and the m<index> in read names; checked).
Each called read-matrix row (contig, 256-bp bin) is assigned to the nearest marker on its chromosome if the bin lies
within 1 kb of the marker's amplicon; rows farther away are off-target and not scored. The called pair of a marker is
the most common unordered pair among its rows (ties: first row).
"""
import collections, glob, gzip, os
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
ROOT = os.environ.get('GRAPE_ROOT', ROOT)      # grape/
# exact_settings copy of accuracy/scripts/score_simulated.py: call sets from SCORE_SETS, output folder from SCORE_OUT
SIM = ROOT + '/simulated_rhampSeq'
RES = ROOT + '/simulated_rhampSeq_results'
OUT = os.environ['SCORE_OUT']
FAM = {'test_F235xDVIT2027xHP1_F2': 'simulated', 'test_F235xDVIT2027xY52212315_F2': 'simulated/simulated'}
SETS = os.environ['SCORE_SETS'].split(',')   # label=root_dir (root holds <family>/simNNNNN/calls.tsv)
SETS = [x.split('=', 1) for x in SETS]
LOW = {'sim00003', 'sim00007', 'sim00008'}
MAXD = 1000            # bp, row-to-marker distance limit
MB = 1_000_000
acc = lambda n: n.rsplit('-hap', 1)[0]
MATACC = {'Vvini-F235', 'Vpias-DVIT2027'}

mk = pd.read_csv(ROOT + '/training_pilot/calibration/markers.tsv', sep='\t')
names = pd.read_csv(SIM + '/test_F235xDVIT2027xHP1_F2/sim00001/reads.npy.gametes.tsv', sep='\t').sampleName.tolist()
gidx = {n: i for i, n in enumerate(names)}
mpos = ((mk.start + mk.end) // 2).to_numpy()
bychr = {c: np.array(sorted(g.index, key=lambda i: mk.start[i])) for c, g in mk.groupby('chrom')}

# ---- templates: 61 panel founders from amplicons.fa; HP1 haplotypes = consensus of the simulator's own reads ----
seqs = {}
with open(ROOT + '/training_pilot/calibration/amplicons.fa') as fh:
    for line in fh:
        if line[0] == '>': nm = line[1:].split()[0]
        else: m, g = nm.split(':'); seqs[(int(m[1:]), int(g[1:]))] = line.strip().upper()
cnt = collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(SIM + '/test_F235xDVIT2027xHP1_F2/simulated/sim*/reads.fa.gz')):
    with gzip.open(f, 'rt') as fh:
        key = None
        for line in fh:
            if line[0] == '>':
                m, g, c, _ = line[1:].strip().split(':'); g = int(g[1:])
                key = (int(m[1:]), g) if (c[0] == 'e' and g >= 61) else None
            elif key: cnt[key][line.strip().upper()] += 1
HPN = {61: 'Vripa-HP1-hap1', 62: 'Vripa-HP1-hap2'}         # g61/g62 = HP1 hap1/hap2 (checked against marker_truth)
for (m, g), c in cnt.items():
    s, n = c.most_common(1)[0]
    if n >= 3 and n > sum(c.values()) / 2: seqs[(m, g)] = s
for g, n in HPN.items(): gidx[n] = g
print('HP1 consensus templates:', {n: sum(1 for (m, gg) in seqs if gg == g) for g, n in HPN.items()})


def ident(m, a, b):
    if a == b: return True
    sa, sb = seqs.get((m, gidx.get(a, -9))), seqs.get((m, gidx.get(b, -9)))
    return sa is not None and sa == sb


def pairscore(c1, c2, t1, t2, e):
    return max(e(c1, t1) + e(c2, t2), e(c1, t2) + e(c2, t1))


def assign_rows(calls):
    """marker index per call row (-1 = off-target)."""
    out = np.full(len(calls), -1)
    for ch, idx in calls.groupby('contig').indices.items():
        if ch not in bychr: continue
        ms = bychr[ch]; st, en = mk.start.to_numpy()[ms], mk.end.to_numpy()[ms]
        lo = calls.pos.to_numpy()[idx]; hi = lo + 256
        d = np.maximum(0, np.maximum(st[None, :] - hi[:, None], lo[:, None] - en[None, :]))   # gap bin <-> amplicon
        j = d.argmin(1); ok = d[np.arange(len(idx)), j] <= MAXD
        out[idx[ok]] = ms[j[ok]]
    return out


def truth_breaks(tb):
    """true haplotype changes from truth.bed: list of (chrom, bp, side, category)."""
    ev = []
    for ch, g in tb.groupby('chrom', sort=False):
        g = g.sort_values('start')
        for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            if a.hapA != b.hapA:
                ev.append((ch, int(b.start), 'A', 'mat_between' if acc(a.hapA) != acc(b.hapA) else 'mat_within'))
            if a.hapB != b.hapB:
                ev.append((ch, int(b.start), 'B', 'pat_within' if acc(a.hapB) == acc(b.hapB) else 'pat_between'))
    return ev


man = {f: pd.read_csv(f'{SIM}/{f}/{s}/manifest.tsv', sep='\t').set_index('sample') for f, s in FAM.items()}
mxo = {f: pd.read_csv(f'{SIM}/{f}/{s}/meiotic_crossovers.tsv', sep='\t') for f, s in FAM.items()}
truth_cache = {}


def truth(fam, s):
    if (fam, s) not in truth_cache:
        d = f'{SIM}/{fam}/{FAM[fam]}/{s}'
        mt = pd.read_csv(d + '/marker_truth.tsv', sep='\t')
        assert (mt.marker == mk.marker).all()
        tb = pd.read_csv(d + '/truth.bed', sep='\t', header=None, names=['chrom', 'start', 'end', 'hapA', 'hapB'])
        truth_cache[(fam, s)] = (mt, tb)
    return truth_cache[(fam, s)]


rows, xrows, hprows = [], [], []
for st, sroot in SETS:
    for fam in FAM:
        for d in sorted(glob.glob(f'{sroot}/{fam}/sim*/')):
            s = d.rstrip('/').split('/')[-1]
            if not os.path.exists(d + 'calls.tsv'): continue
            c = pd.read_csv(d + 'calls.tsv', sep='\t')
            mt, tb = truth(fam, s)
            c['m'] = assign_rows(c)
            # offered founders per chromosome (window_founders, via map.tsv when the run windowed a subset)
            wf = np.load(d + 'window_founders.npy'); allnames = [l.strip() for l in open(d + 'all_founders.txt')]
            if os.path.exists(d + 'map.tsv'):
                mp = pd.read_csv(d + 'map.tsv', sep='\t'); mp = mp[mp.use == 1]
                offered = {ch: set(allnames[i] for i in wf[r // 512]) for ch, r in mp.groupby('contig').row.min().items()}
            else:
                offered = {ch: set(allnames[i] for i in wf[0]) for ch in c.contig.unique()}
            # row-level name accuracy (secondary)
            on = c[c.m >= 0]
            rh = np.array([pairscore(a, b, mt.hapA[m], mt.hapB[m], lambda x, y: x == y) for a, b, m in zip(on.parent1, on.parent2, on.m)])
            # per-marker majority call
            mc = {}
            for m, g in on.groupby('m', sort=False):
                pr = collections.Counter(tuple(sorted(p)) for p in zip(g.parent1, g.parent2)).most_common(1)[0][0]
                mc[m] = pr
            ms = np.array(sorted(mc, key=lambda m: (mk.chrom[m], mk.start[m])))
            H = collections.defaultdict(list)
            standin = {}
            for m in ms:
                c1, c2 = mc[m]; t1, t2 = mt.hapA[m], mt.hapB[m]
                e_n = lambda x, y: x == y; e_a = lambda x, y: acc(x) == acc(y); e_i = lambda x, y: ident(m, x, y)
                H['name'].append(pairscore(c1, c2, t1, t2, e_n)); H['acc'].append(pairscore(c1, c2, t1, t2, e_a))
                H['ident'].append(pairscore(c1, c2, t1, t2, e_i))
                H['mat_name'].append(t1 in (c1, c2)); H['mat_acc'].append(acc(t1) in (acc(c1), acc(c2)))
                H['mat_ident'].append(ident(m, t1, c1) or ident(m, t1, c2))
                H['pat_name'].append(t2 in (c1, c2)); H['pat_acc'].append(acc(t2) in (acc(c1), acc(c2)))
                H['pat_ident'].append(ident(m, t2, c1) or ident(m, t2, c2))
                H['pat_tmpl_known'].append((m, gidx.get(t2, -9)) in seqs)
                of = offered.get(mk.chrom[m], set())
                H['ceil'].append(((t1 in of) + (t2 in of)) / 2); H['ceil_mat'].append(t1 in of)
                # stand-in for the paternal haplotype: the called haplotype not explaining the maternal one
                for e in (e_n, e_a, e_i):
                    if e(c1, t1): standin[m] = c2; break
                    if e(c2, t1): standin[m] = c1; break
            H = {k: np.array(v, float) for k, v in H.items()}
            # ---- recombination at marker level, over this sample's called markers ----
            ev = truth_breaks(tb)
            chm = mk.chrom.to_numpy()[ms]; pos = mpos[ms]
            same = chm[1:] == chm[:-1]
            pair = [mc[m] for m in ms]
            cchg = np.array([same[i] and pair[i] != pair[i + 1] for i in range(len(ms) - 1)])
            cachg = np.array([same[i] and sorted(map(acc, pair[i])) != sorted(map(acc, pair[i + 1])) for i in range(len(ms) - 1)])
            gap_mid = (pos[1:] + pos[:-1]) / 2
            gapdist = lambda ks, bp: np.maximum(0, np.maximum(pos[:-1][ks] - bp, bp - pos[1:][ks]))   # bp to the gap a called change lies in
            # in-panel (maternal) side of the call: the called haplotypes of F2-35 or DVIT2027, carried over markers with none
            side, cur = [], ()
            for m in ms:
                t = tuple(sorted(x for x in mc[m] if acc(x) in MATACC))
                if t: cur = t
                side.append(cur)
            cmchg = np.array([same[i] and side[i] != side[i + 1] and side[i] != () for i in range(len(ms) - 1)])
            # visible true changes: a truth.bed boundary that changes the true side between two consecutive called markers
            vis = []
            for ch, bp, side, cat in ev:
                k = np.flatnonzero(same & (chm[:-1] == ch) & (pos[:-1] < bp) & (pos[1:] >= bp))
                if len(k) == 0: continue
                k = k[0]; col = 'hapA' if side == 'A' else 'hapB'
                if mt[col][ms[k]] != mt[col][ms[k + 1]]: vis.append((k, bp, cat))
            vis_k = np.array([v[0] for v in vis], int); vis_bp = np.array([v[1] for v in vis], float)
            ck = np.flatnonzero(cchg); cak = np.flatnonzero(cachg)

            def found(k, bp, calls_k, chrom):
                if len(calls_k) == 0: return (False, False, False)
                same_ch = chm[calls_k] == chrom
                dk = np.abs(calls_k - k)[same_ch]; dbp = gapdist(calls_k, bp)[same_ch]
                if len(dk) == 0: return (False, False, False)
                return (dk.min() <= 1, dk.min() <= 5, dbp.min() <= MB)
            cat_n = collections.Counter(); cat_f = collections.defaultdict(lambda: np.zeros(3, int)); cat_fa = collections.Counter()
            for (k, bp, cat) in vis:
                cat_n[cat] += 1; cat_f[cat] += np.array(found(k, bp, ck, chm[k]), int)
                cat_fa[cat] += found(k, bp, cak, chm[k])[2]
            def false_calls(calls_k, true_k, true_bp):
                n = 0
                for j in calls_k:
                    msk = chm[true_k] == chm[j] if len(true_k) else np.array([], bool)
                    if not (len(true_k) and (gapdist(np.full(msk.sum(), j), true_bp[msk]) <= MB).any()): n += 1
                return n
            mb_mask = np.array([v[2] == 'mat_between' for v in vis], bool)
            mat_mask = np.array([v[2].startswith('mat') for v in vis], bool)
            cmk = np.flatnonzero(cmchg)
            mat_found = sum(found(k, bp, cmk, chm[k])[2] for (k, bp, cat) in vis if cat.startswith('mat'))
            fcm = false_calls(cmk, vis_k[mat_mask] if len(vis) else vis_k, vis_bp[mat_mask] if len(vis) else vis_bp)
            fc = false_calls(ck, vis_k, vis_bp)
            fca = false_calls(cak, vis_k[mb_mask] if len(vis) else vis_k, vis_bp[mb_mask] if len(vis) else vis_bp)
            mx = mxo[fam][mxo[fam]['sample'] == s]
            nvis = sum(cat_n.values()); nf = sum(cat_f.values()) if cat_f else np.zeros(3, int)
            # row-level pair changes (as in deliver/summary): consecutive called rows by position
            cs = c.sort_values(['contig', 'pos', 'src_row']); pr_ = (cs.parent1 + '|' + cs.parent2).to_numpy(); ct = cs.contig.to_numpy()
            row_chg = int(((pr_[1:] != pr_[:-1]) & (ct[1:] == ct[:-1])).sum())
            nchr = 19
            r = dict(set=st, family=fam.replace('test_F235xDVIT2027x', '').replace('_F2', ''), sample=s, low_reads=s in LOW,
                     rows_called=len(c), rows_offtarget=int((c.m < 0).sum()), markers_called=len(ms),
                     markers_with_reads=int((mt.profile_depth > 0).sum()),
                     hap_name=100 * H['name'].mean() / 2, pair_exact=100 * (H['name'] == 2).mean(),
                     hap_acc=100 * H['acc'].mean() / 2, pair_acc=100 * (H['acc'] == 2).mean(),
                     hap_ident=100 * H['ident'].mean() / 2, pair_ident=100 * (H['ident'] == 2).mean(),
                     hap_name_rows=100 * rh.mean() / 2,
                     mat_name=100 * H['mat_name'].mean(), mat_acc=100 * H['mat_acc'].mean(), mat_ident=100 * H['mat_ident'].mean(),
                     pat_name=100 * H['pat_name'].mean(), pat_acc=100 * H['pat_acc'].mean(), pat_ident=100 * H['pat_ident'].mean(),
                     pat_tmpl_known=100 * H['pat_tmpl_known'].mean(),
                     ceiling_hap=100 * H['ceil'].mean(), ceiling_mat=100 * H['ceil_mat'].mean(),
                     true_meiotic_xo=len(mx), true_meiotic_mat=int((mx.transmission == 'maternal').sum()),
                     true_meiotic_pat=int((mx.transmission == 'paternal').sum()), true_changes_bed=len(ev),
                     true_vis=nvis, true_vis_mat_between=cat_n['mat_between'], true_vis_mat_within=cat_n['mat_within'],
                     true_vis_pat_within=cat_n['pat_within'],
                     called_changes=len(ck), called_acc_changes=len(cak), row_pair_changes=row_chg,
                     true_vis_per_chr=nvis / nchr, called_per_chr=len(ck) / nchr,
                     found_1marker=int(nf[0]), found_5markers=int(nf[1]), found_1mb=int(nf[2]),
                     found_1mb_pct=100 * nf[2] / max(1, nvis), false_changes=fc,
                     mat_between_found_1mb=int(cat_f['mat_between'][2]) if 'mat_between' in cat_f else 0,
                     mat_within_found_1mb=int(cat_f['mat_within'][2]) if 'mat_within' in cat_f else 0,
                     pat_within_found_1mb=int(cat_f['pat_within'][2]) if 'pat_within' in cat_f else 0,
                     mat_between_found_1mb_acc=cat_fa['mat_between'], false_acc_changes=fca,
                     true_vis_mat=int(mat_mask.sum()), called_mat_side_changes=len(cmk), mat_found_1mb_mat_side=int(mat_found),
                     false_mat_side_changes=fcm)
            rows.append(r)
            for (k, bp, cat) in vis:
                f3 = found(k, bp, ck, chm[k])
                xrows.append(dict(set=st, family=r['family'], sample=s, chrom=chm[k], breakpoint=bp, category=cat,
                                  marker_left=mk.marker[ms[k]], marker_right=mk.marker[ms[k + 1]],
                                  called_within_1marker=f3[0], called_within_5markers=f3[1], called_within_1mb=f3[2],
                                  acc_change_within_1mb=found(k, bp, cak, chm[k])[2]))
            if 'HP1' in fam:
                sm = [m for m in ms if m in standin]
                sacc = collections.Counter(acc(standin[m]) for m in sm)
                sv = [(mk.chrom[m], standin[m], mt.hapB[m]) for m in sorted(sm, key=lambda m: (mk.chrom[m], mk.start[m]))]
                s_chg = sum(1 for a, b in zip(sv[:-1], sv[1:]) if a[0] == b[0] and a[1] != b[1])
                s_achg = sum(1 for a, b in zip(sv[:-1], sv[1:]) if a[0] == b[0] and acc(a[1]) != acc(b[1]))
                hp_chg = sum(1 for a, b in zip(sv[:-1], sv[1:]) if a[0] == b[0] and a[2] != b[2])
                hp_known = [m for m in sm if (m, gidx[mt.hapB[m]]) in seqs]
                ceil_id = 100 * np.mean([any(seqs.get((m, g)) == seqs[(m, gidx[mt.hapB[m]])] for g in range(61)) for m in hp_known])
                si = np.mean([ident(m, standin[m], mt.hapB[m]) for m in sm if (m, gidx[mt.hapB[m]]) in seqs]) * 100
                hprows.append(dict(set=st, sample=s, low_reads=s in LOW, markers_with_standin=len(sm),
                                   standin_identical_to_HP1_pct=si, panel_has_identical_to_HP1_pct=ceil_id,
                                   HP1_template_known_pct=100 * len(hp_known) / max(1, len(sm)),
                                   top_standins='; '.join(f'{a} {100 * n / len(sm):.0f}%' for a, n in sacc.most_common(4)),
                                   standin_name_changes=s_chg, standin_acc_changes=s_achg, true_HP1_switches_visible=hp_chg,
                                   **{f'standin_{a}': 100 * n / len(sm) for a, n in sacc.items()}))
            print(st, fam, s, f"name {r['hap_name']:.1f} acc {r['hap_acc']:.1f} ident {r['hap_ident']:.1f} mat {r['mat_name']:.1f}", flush=True)

D = pd.DataFrame(rows)
D.to_csv(OUT + '/scores_per_sample.tsv', sep='\t', index=False, float_format='%.2f')
pd.DataFrame(xrows).to_csv(OUT + '/crossovers_per_sample.tsv', sep='\t', index=False)
HPD = pd.DataFrame(hprows).fillna(0)
lead = ['set', 'sample', 'low_reads', 'markers_with_standin', 'HP1_template_known_pct', 'standin_identical_to_HP1_pct', 'panel_has_identical_to_HP1_pct', 'top_standins',
        'standin_name_changes', 'standin_acc_changes', 'true_HP1_switches_visible']
HPD[lead + sorted(c for c in HPD.columns if c not in lead)].to_csv(OUT + '/hp1_standins.tsv', sep='\t', index=False, float_format='%.2f')
num = [c for c in D.columns if c not in ('set', 'family', 'sample', 'low_reads')]
out = []
for (st, fam), g in D.groupby(['set', 'family'], sort=False):
    for subset, gg in (('all', g), ('without_low_read', g[~g.low_reads])):
        for stat in ('median', 'mean'):
            v = getattr(gg[num], stat)(); out.append(dict(set=st, family=fam, samples=subset, n=len(gg), stat=stat, **v.to_dict()))
pd.DataFrame(out).to_csv(OUT + '/scores_by_family.tsv', sep='\t', index=False, float_format='%.2f')
print('done', len(D), 'sample x set rows')
