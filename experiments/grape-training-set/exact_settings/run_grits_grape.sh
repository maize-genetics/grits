#!/usr/bin/env bash
# run_grits_grape.sh -- one grape sample, reads -> GRITS founder calls (BED), with the exact settings in EXACT_PARAMETERS.md.
#
# Usage:  bash run_grits_grape.sh            (edit the variables below first)
#    or:  READS=... SAMPLE=... OUT=... bash run_grits_grape.sh   (any variable can be set from the environment)
#
# Steps: 1 phg-ropewalk refmap (standard grape settings) -> 2 grape_prepare.py (founder selection, 512-row windows)
#        -> 3 ropebwt_npy_to_matrix.py (model input) -> 4 grape_decode.py (decode, preset placedfix_hetdel_hs_peel
#        without peel; whole-chromosome decode, factorised, in EVERY mode; amplicon and whole-genome alike)
#        -> 5 one BED per sample (chr01..chr19 concatenated)
# Decoding is whole-chromosome only (GRITS decision of 21 Dec 2026, CLAUDE.md "Decoding invariant: whole chromosome
# only"). The earlier window + peel modes (grape61; maize_* before 21 Dec) were removed: results sent before
# 18 Dec 2026 are reproducible only from GRITS commit f0662cb (branch grape-decode-modes; see EXACT_PARAMETERS.md).
set -euo pipefail

# ---------------- inputs (edit) ----------------
READS=${READS:-<reads.fa.gz>}            # one single-end FASTA/FASTQ (gz ok). Paired data: pass one mate file only (see doc)
SAMPLE=${SAMPLE:-<sample_name>}          # used for folder and file names
OUT=${OUT:-<out_dir>}                    # everything is written under OUT/SAMPLE/
MODEL=${MODEL:-grape61_v2wgs}            # grape61_v2wgs = RECOMMENDED (18 Dec 2026): grape model trained on amplicon +
                                         #   whole-genome data, all 61 haplotypes, whole-chromosome decode without peel
                                         # maize_best25 = maize model, reference + 24 best-supported haplotypes per chromosome
                                         # maize_parents = maize model, only the haplotypes listed in PARENTS
                                         # (all modes: whole-chromosome decode, no peel, factorised; grape61 was removed)
PARENTS=${PARENTS:-}                     # for maize_parents: comma-separated haplotype names, e.g.
                                         # Vvini-F235-hap1,Vvini-F235-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2
# ---------------- software and data (edit) ----------------
RB3=${RB3:-${PHG_ROPEWALK:-<phg-ropewalk>}}   # phg-ropewalk binary (PHG-Ropewalk, formerly ropebwt3-phg; any path, also a
                                         #   pre-rename build called ropebwt3): release 1.0 (tag phg-ropewalk-1.0) or later,
                                         #   or any build from a96d921 on (needs --no-tsv; sorted hits by default).
                                         #   Add --original-hit-order to step 1 to reproduce pre-a96d921 matrices.
                                         #   Set via RB3 or PHG_ROPEWALK
INDEX_DIR=${INDEX_DIR:-<index_dir>}      # Vitis_subset_index: pan.fmd, pan.fmd.ssa, pan.fmd.len.gz, pan.k50_s200.lift
GRITS_REPO=${GRITS_REPO:-<grits_repo>}   # GRITS checkout (folder that contains src/python/crf/train_diploid_indel.py);
                                         # grape61_v2wgs needs branch grape-decode-modes (commit in EXACT_PARAMETERS.md)
HELPERS=${HELPERS:-<helper_dir>}         # folder with grape_prepare.py and grape_decode.py
PYTHON=${PYTHON:-python}                 # Python with torch, lightning, numpy, pandas (see doc for versions)
GRAPE_V2_CKPT=${GRAPE_V2_CKPT:-<grape_v2wgs_checkpoint>}   # grape-v2wgs-stage2/last.ckpt (sha256 ff088234...)
MAIZE_CKPT=${MAIZE_CKPT:-<maize_checkpoint>}   # v6cfullfe-stage2B/last.ckpt (sha256 8dbe647f...)
THREADS=${THREADS:-8}                    # refmap threads (output does not depend on it)
DEVICE=${DEVICE:-auto}                   # gpu | cpu | auto (= our reference runs: grape models on GPU, maize on CPU)
GPU_ID=${GPU_ID:-0}                      # which GPU when DEVICE=gpu
CPU_THREADS=${CPU_THREADS:-2}            # torch threads for a CPU decode (our maize runs used 2)
DECODE_BATCH=${DECODE_BATCH:-64}         # windows per encoder batch (every mode); 64 = our checksums (another value
                                         # can change a few calls)
XO_GAP_BP=${XO_GAP_BP:-}                 # OPTIONAL and OFF by default (empty): distance-aware switch cost.
                                         # Set 77563 (the amplicon row spacing the model's switch rate was fitted at) to try
                                         # it; it is then applied to every sample. Not recommended (EXACT_PARAMETERS.md, R)
# ----------------------------------------------------------

D=$OUT/$SAMPLE; A=$D/align; mkdir -p "$A"
case $MODEL in grape61_v2wgs|maize_best25|maize_parents) ;;
  grape61) echo "MODEL grape61 (amplicon-only model, 512-row window + peel decode) was removed on 21 Dec 2026: GRITS" \
             "decodes whole chromosomes only (CLAUDE.md, 'Decoding invariant: whole chromosome only'). Use" \
             "grape61_v2wgs, or GRITS commit f0662cb to reproduce earlier grape61 results." >&2; exit 2;;
  *) echo "MODEL must be grape61_v2wgs, maize_best25 or maize_parents" >&2; exit 2;; esac
[ "$DEVICE" = auto ] && { case $MODEL in grape61_v2wgs) DEVICE=gpu;; *) DEVICE=cpu;; esac; }

# 1. align (standard grape refmap settings; every option is explained in EXACT_PARAMETERS.md). --no-tsv: the per-read
#    table is not used by any later step, so it is not written (read counts by status are in refmap.log)
if [ ! -s "$A/reads.npy" ]; then
  "$RB3" refmap -M -t "$THREADS" -l 19 --ref-prefix=PN40024-T2T_ --lift="$INDEX_DIR/pan.k50_s200.lift" --max-occ=-1 \
    --ps4g="$A/reads.ps4g" --bin-size=256 --npy="$A/reads.npy" --anchor-dist-npy --anchor-dist-thresh=2000 \
    --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp --placed-min-chr-agree=1 --exact-min-asm-agree=1 \
    --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1 \
    --filter-stats --err-stats --no-tsv \
    "$INDEX_DIR/pan.fmd" "$READS" 2> "$A/refmap.log"
fi

# 2. founders offered + 512-row windows (the decode folder must be named after the sample: BED names use it)
P=$D/$MODEL/$SAMPLE; mkdir -p "$(dirname "$P")"
DEC_OPTS=(--decode wholechrom --no-peel --factorised --batch "$DECODE_BATCH")   # every mode (whole chromosome only)
if [ -n "$XO_GAP_BP" ]; then DEC_OPTS+=(--xo-gap "$XO_GAP_BP"); fi
case $MODEL in
  grape61_v2wgs)
    ALL=$(tail -n +2 "$A/reads.npy.gametes.tsv" | cut -f2 | LC_ALL=C sort | paste -sd, -)   # all 61, plain (C-locale) sorted order
    "$PYTHON" -I "$HELPERS/grape_prepare.py" "$A" "$P" --only "$ALL" > "$P.prep.log"
    N=61; CKPT=$GRAPE_V2_CKPT ;;
  maize_best25)
    "$PYTHON" -I "$HELPERS/grape_prepare.py" "$A" "$P" --select chrom > "$P.prep.log"      # --keep 25 --min-rows 64 --ref PN40024-T2T are the defaults
    N=25; CKPT=$MAIZE_CKPT ;;
  maize_parents)
    [ -n "$PARENTS" ] || { echo "set PARENTS for maize_parents" >&2; exit 2; }
    "$PYTHON" -I "$HELPERS/grape_prepare.py" "$A" "$P" --only "$PARENTS" > "$P.prep.log"
    N=$(echo "$PARENTS" | tr ',' '\n' | wc -l); CKPT=$MAIZE_CKPT ;;
esac

# 3. model input matrix
"$PYTHON" -I "$GRITS_REPO/src/python/crf/ropebwt_npy_to_matrix.py" --npy="$P/raw.npy" --bins="$P/raw.npy.bins.tsv" \
  --gametes="$P/raw.npy.gametes.tsv" --num-parents "$N" --window-size 512 --anchor-dist-npy --emit-read-counts \
  --out="$P/windowed.npy" > "$P/n2m.log"

# 4. decode (infer_real_founder_pairs, whole chromosome, preset placedfix_hetdel_hs_peel without peel, factorised,
#    route=True, knockout=homoroute; BED gaps filled)
if [ "$DEVICE" = gpu ]; then
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU_ID "$PYTHON" -I "$HELPERS/grape_decode.py" "$GRITS_REPO" "$CKPT" "$P" ${DEC_OPTS[@]+"${DEC_OPTS[@]}"} > "$P/decode.stdout" 2>&1
else
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$CPU_THREADS "$PYTHON" -I "$HELPERS/grape_decode.py" "$GRITS_REPO" "$CKPT" "$P" ${DEC_OPTS[@]+"${DEC_OPTS[@]}"} > "$P/decode.stdout" 2>&1
fi

# 5. one BED for the sample (header once, chromosomes in order)
BED=$D/${SAMPLE}.${MODEL}.imputed.bed
first=1; : > "$BED"
for f in $(ls "$P"/bed/*_imputed.bed | LC_ALL=C sort); do
  if [ $first = 1 ]; then cat "$f" >> "$BED"; first=0; else tail -n +2 "$f" >> "$BED"; fi
done
echo "$SAMPLE $MODEL ($DEVICE): $(head -1 "$P/decode_summary.txt"); BED $BED ($(($(wc -l < "$BED") - 1)) segments)"
grep '^decode:' "$P/decode_summary.txt" || true
echo "md5 reads.npy $(md5sum < "$A/reads.npy" | cut -c1-32)  calls.tsv $(md5sum < "$P/calls.tsv" | cut -c1-32)  BED $(md5sum < "$BED" | cut -c1-32)"
