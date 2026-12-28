"""compare_calls.py OUT.tsv LABEL_A=ROOT_A LABEL_B=ROOT_B  (roots hold <family>/simNNNNN/{calls.tsv,bed/})
Per sample: calls.tsv byte-identical, BED byte-identical, rows called in each, rows called in both (same contig, bin,
source row), and of those the share with the same unordered founder pair."""
import filecmp, glob, os, sys
import pandas as pd
out, (la, ra), (lb, rb) = sys.argv[1], sys.argv[2].split('=', 1), sys.argv[3].split('=', 1)
rows = []
for d in sorted(glob.glob(f'{ra}/*/sim*/calls.tsv')):
    rel = os.path.relpath(os.path.dirname(d), ra); e = f'{rb}/{rel}'
    if not os.path.exists(e + '/calls.tsv'): continue
    A = pd.read_csv(d, sep='\t'); B = pd.read_csv(e + '/calls.tsv', sep='\t')
    k = lambda x: x.assign(pair=[tuple(sorted(p)) for p in zip(x.parent1, x.parent2)]).drop_duplicates(['contig', 'pos', 'src_row'])
    M = k(A).merge(k(B), on=['contig', 'pos'], suffixes=('_a', '_b'))       # same contig and bin (row ids differ between alignments)
    M = M.drop_duplicates(['contig', 'pos'])
    ba = sorted(glob.glob(os.path.dirname(d) + '/bed/*.bed')); bb = sorted(glob.glob(e + '/bed/*.bed'))
    rows.append(dict(family=rel.split('/')[0].split('x')[-1].replace('_F2', ''), sample=rel.split('/')[1],
                     calls_identical=filecmp.cmp(d, e + '/calls.tsv', shallow=False),
                     bed_identical=len(ba) == len(bb) and all(filecmp.cmp(x, y, shallow=False) for x, y in zip(ba, bb)),
                     **{f'{la}_rows': len(A), f'{lb}_rows': len(B)}, bins_both=len(M),
                     same_pair_pct=round(100 * (M.pair_a == M.pair_b).mean(), 2) if len(M) else float('nan')))
D = pd.DataFrame(rows); D.to_csv(out, sep='\t', index=False)
print(D.groupby('family').agg(n=('sample', 'size'), calls_identical=('calls_identical', 'sum'), bed_identical=('bed_identical', 'sum'),
      same_pair_pct_median=('same_pair_pct', 'median'), same_pair_pct_min=('same_pair_pct', 'min')).to_string())
