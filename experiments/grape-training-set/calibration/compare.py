import sys, pandas as pd
real = pd.read_csv('/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_full/calibration/real_stats/real_vs_pilot.tsv', sep='\t')
real = real[real['sample'].str.startswith('T')]
cols = ['rows', 'reads', 'occ_bins', 'rows_per_bin', 'match', 'deletion', 'med_match', 'le2', 'no_parent', 'no_label_match',
        'offtarget_rows', 'offtarget_bins', 'ev0', 'ev1', 'ev_gt1', 'st_FILTERED', 'st_EXACT']
out = {}
for _, r in real.iterrows():
    out[r['sample']] = r[cols]
for c in sys.argv[1:]:
    s = pd.read_csv(f'{c}.stats.tsv', sep='\t')
    for t in ['T20_18', 'T20_27', 'T69_15']:
        x = s[s['sample'].str.contains(t)]
        if len(x):
            out[f'{c}:{t}(n={len(x)})'] = x[cols].mean()
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print(pd.DataFrame(out).T.round(4).to_string())
