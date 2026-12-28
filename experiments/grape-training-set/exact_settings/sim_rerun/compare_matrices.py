"""compare_matrices.py OUT.tsv LABEL_A=ROOT_A LABEL_B=ROOT_B  (roots hold <family>/simNNNNN/{reads.npy,reads.npy.bins.tsv,refmap.tsv.gz})
Per sample: read-matrix rows, read status counts (refmap.tsv column 3), and share of A's rows present in B with identical values."""
import gzip, sys, collections, os
import numpy as np, pandas as pd
out, (la, ra), (lb, rb) = sys.argv[1], sys.argv[2].split('=', 1), sys.argv[3].split('=', 1)
fams = ['test_F235xDVIT2027xHP1_F2', 'test_F235xDVIT2027xY52212315_F2']
def load(d):
    a = np.load(d + '/reads.npy'); b = pd.read_csv(d + '/reads.npy.bins.tsv', sep='\t')
    st = collections.Counter()
    with gzip.open(d + '/refmap.tsv.gz', 'rt') as fh:
        for l in fh: st[l.split('\t', 3)[2]] += 1
    return a, b, st
rows = []
for f in fams:
    for s in sorted(os.listdir(f'{ra}/{f}')):
        if not s.startswith('sim') or not os.path.exists(f'{rb}/{f}/{s}/reads.npy'): continue
        A, BA, SA = load(f'{ra}/{f}/{s}'); B, BB, SB = load(f'{rb}/{f}/{s}')
        ka = {(c, x, tuple(r)) for c, x, r in zip(BA.contig, BA['bin'], A)}
        kb = collections.Counter((c, x, tuple(r)) for c, x, r in zip(BB.contig, BB['bin'], B))
        same = sum(1 for c, x, r in zip(BA.contig, BA['bin'], A) if kb[(c, x, tuple(r))] > 0)
        sameloc = len(set(zip(BA.contig, BA['bin'])) & set(zip(BB.contig, BB['bin'])))
        r = dict(family=f.split('x')[-1].replace('_F2', ''), sample=s, **{f'{la}_rows': len(A), f'{lb}_rows': len(B)},
                 bins_shared=sameloc, **{f'{la}_rows_identical_in_{lb}_pct': round(100 * same / max(1, len(A)), 3)},
                 byte_identical=bool(A.shape == B.shape and (A == B).all() and BA.equals(BB)))
        for k in ('EXACT', 'PLACED', 'FILTERED', 'MULTI', 'UNPLACED'):
            r[f'{la}_{k}'] = SA.get(k, 0); r[f'{lb}_{k}'] = SB.get(k, 0)
        r[f'{la}_other_status'] = sum(v for k, v in SA.items() if k not in ('EXACT', 'PLACED', 'FILTERED', 'MULTI', 'UNPLACED'))
        r[f'{lb}_other_status'] = sum(v for k, v in SB.items() if k not in ('EXACT', 'PLACED', 'FILTERED', 'MULTI', 'UNPLACED'))
        rows.append(r)
D = pd.DataFrame(rows); D.to_csv(out, sep='\t', index=False)
print(D.drop(columns=['sample']).groupby('family').sum(numeric_only=True).T.to_string())
