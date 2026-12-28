Exact-settings re-run of the 40 simulated grape rhAmpSeq samples (16 December 2026, cbsubl02)

Question: a colleague ran GRITS on grape "from defaults" and got different results. Do our exact settings, applied
from the raw simulated reads, reproduce our earlier results (made from the colleague's alignments)?
Parameter write-up: ../../run_guide/EXACT_PARAMETERS.md ; one-sample script: ../../run_guide/run_grits_grape.sh

Results (all measured)
 1. The colleague's refmap command (refmap.log, same in all 40) has exactly our options; only -t 16 (ours 8) and paths
    differ; binary prints the same version 3.10-r281 (ours: ropebwt3-phg ca21f5f).
 2. Re-aligning all 40 reads.fa.gz (single-end, one input file) with our binary/index/settings: reads.npy, sidecars,
    refmap.tsv and ps4g body byte-identical to the colleague's, 40/40 (compare/matrices_colleague_vs_ours.tsv).
 3. Decodes from our alignment = decodes from theirs = our 15-Dec calls, byte for byte (calls.tsv and BED), 40/40,
    grape model (GPU 0, grape-wt 01b30dd) and maize best25 / parents (CPU, OMP 2) (compare/calls_colleague_vs_ours_*.tsv).
    Scores therefore identical: compare/headline_all40.txt; per sample scores/scores_per_sample.tsv.
 4. Defaults ladder, Y52212315 family (arms/; sim00001-3 + sim00011-20 for defaults/maxocc, sim00011-20 for
    maxocc_l19/std_l31, sim00012/14/17 for nolocal/nofilt; fewer samples for time):
      defaults (only --ref-prefix --lift --npy --ps4g --anchor-dist-npy), maxocc (+--max-occ=-1), maxocc_l19 (+-l 19):
        ~47% by name vs 97% standard (grape model; maize similar) -- compare/headline_arms_sim11-20.txt, headline_arms_13.txt
      std_l31 (standard with -l 31): byte-identical matrices to standard -> -l irrelevant here
      nolocal (standard minus --lift-local-win/--lift-chain-nb/--lift-chain-interp): 48.8%; nofilt (minus read/error
        filters): 96.6%; standard 96.2% (n=3) -- compare/headline_split_3samples.txt, scores_split/
      => the lift-local/chain options are what matter; without them ~half the rows land >1 kb off any amplicon.
 5. refmap determinism: -t 1/4/8 (determinism/) and the colleague's -t 16 give byte-identical output.
 6. run_grits_grape.sh end-to-end on Y52212315 sim00002 (script_test/): grape61 GPU, maize_best25 CPU, maize_parents CPU
    calls.tsv identical to the runs above. script_test_cpu/: same grape61 on CPU differs at 1 of 4,614 rows (0.02%).

Folders
 align_ours/<family>/simNNNNN       our refmap outputs (standard settings, -t 8)
 calls_our_aln/<set>/<family>/...   decodes of align_ours (grape_v1_all61, maize_best25, maize_parents)
 calls_colleague_aln/grape_v1_all61 GPU re-decode of the colleague's alignments (reproduces the 15-Dec calls exactly)
 check_repro/                       maize CPU re-decodes of 3 colleague-aligned samples with realdata-wt and grape-wt (identical)
 arms/align_<arm>, arms/calls_<arm> defaults-ladder alignments and decodes (Y52212315 family)
 determinism/t{1,4,8}               refmap thread test, Y52212315 sim00002
 scores/, scores_split/             score_simulated.py output (copy of accuracy/ scorer; sets via SCORE_SETS)
 compare/                           matrix and call comparisons, headline tables
 scripts/                           align_one.sh (modes), align_all.sh, align_arms*.sh, prep_one.sh, maize_*.sh,
                                    grape_decode_gpu.sh, decode_arms.sh, score_simulated.py, compare_*.py, headline.py
 logs/
Colleague-alignment call sets used for the "colleague_aln" rows: ../grape_v1_all61, ../maize_best25, ../maize_parents (unchanged).
