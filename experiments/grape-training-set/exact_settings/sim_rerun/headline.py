"""headline.py SCORES_DIR [samples...] : medians per set x family of the headline columns from scores_per_sample.tsv
(optionally restricted to the listed samples)."""
import sys, pandas as pd
D = pd.read_csv(sys.argv[1] + '/scores_per_sample.tsv', sep='\t')
if len(sys.argv) > 2: D = D[D['sample'].isin(sys.argv[2:])]
cols = dict(hap_name='by_name', hap_acc='accession', hap_ident='identical_seq', mat_name='maternal_by_name',
            true_vis_per_chr='true_changes_per_chr', called_per_chr='called_changes_per_chr', found_1mb_pct='true_found_1Mb_pct',
            false_changes='false_changes')
T = D.groupby(['family', 'set'], sort=False)[list(cols)].median().rename(columns=cols)
T.insert(0, 'n', D.groupby(['family', 'set'], sort=False).size())
print(T.round(2).to_string())
