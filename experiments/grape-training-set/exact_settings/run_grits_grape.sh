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
READS=${READS:-<reads.fa.gz>}            # one single-end FASTA/FASTQ file (gz ok; not a pipe or -). Paired data: pass one mate file only (see doc)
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
                                         #   Add --original-hit-order to step 1 (and use a fresh OUT) to reproduce
                                         #   pre-a96d921 matrices.
                                         #   Set via RB3 or PHG_ROPEWALK
INDEX_DIR=${INDEX_DIR:-<index_dir>}      # Vitis_subset_index: pan.fmd, pan.fmd.ssa, pan.fmd.len.gz, pan.k50_s200.lift
GRITS_REPO=${GRITS_REPO:-<grits_repo>}   # GRITS checkout (folder that contains src/python/crf/train_diploid_indel.py);
                                         # grape61_v2wgs needs branch grape-decode-modes (commit in EXACT_PARAMETERS.md)
HELPERS=${HELPERS:-<helper_dir>}         # folder with grape_prepare.py and grape_decode.py
PYTHON=${PYTHON:-python}                 # Python with torch, lightning, numpy, pandas (see doc for versions)
GRAPE_V2_CKPT=${GRAPE_V2_CKPT:-<grape_v2wgs_checkpoint>}   # grape-v2wgs-stage2/last.ckpt (sha256 ff088234...)
MAIZE_CKPT=${MAIZE_CKPT:-<maize_checkpoint>}   # v6cfullfe-stage2B/last.ckpt (sha256 8dbe647f...)
THREADS=${THREADS:-8}                    # refmap threads (output does not depend on it)
ACCEPT_ALIGNMENT=${ACCEPT_ALIGNMENT:-}   # 1 = reuse an existing alignment without a complete settings record (made by an
                                         #   earlier version of this script): only if you know how it was made
DEVICE=${DEVICE:-auto}                   # gpu | cpu | auto (= our reference runs: grape models on GPU, maize on CPU)
GPU_ID=${GPU_ID:-0}                      # which GPU when DEVICE=gpu
CPU_THREADS=${CPU_THREADS:-2}            # torch threads for a CPU decode (our maize runs used 2)
DECODE_BATCH=${DECODE_BATCH:-64}         # windows per encoder batch (every mode); 64 = our checksums (another value
                                         # can change a few calls)
XO_GAP_BP=${XO_GAP_BP:-}                 # OPTIONAL and OFF by default (empty): distance-aware switch cost.
                                         # Set 77563 (the amplicon row spacing the model's switch rate was fitted at) to try
                                         # it; it is then applied to every sample. Not recommended (EXACT_PARAMETERS.md, R)
# ----------------------------------------------------------

case $SAMPLE in ""|"<"*|*/*|.|..) echo "STOP: SAMPLE must be a plain name, not a path: $SAMPLE" >&2; exit 2;; esac
case $MODEL in grape61_v2wgs|maize_best25|maize_parents) ;;
  grape61) echo "MODEL grape61 (amplicon-only model, 512-row window + peel decode) was removed on 21 Dec 2026: GRITS" \
             "decodes whole chromosomes only (CLAUDE.md, 'Decoding invariant: whole chromosome only'). Use" \
             "grape61_v2wgs, or GRITS commit f0662cb to reproduce earlier grape61 results." >&2; exit 2;;
  *) echo "MODEL must be grape61_v2wgs, maize_best25 or maize_parents" >&2; exit 2;; esac
[ "$DEVICE" = auto ] && { case $MODEL in grape61_v2wgs) DEVICE=gpu;; *) DEVICE=cpu;; esac; }
D=$OUT/$SAMPLE; A=$D/align; mkdir -p "$A"

# 1. align (standard grape refmap settings; every option is explained in EXACT_PARAMETERS.md). --no-tsv: the per-read
#    table is not used by any later step, so it is not written (read counts by status are in refmap.log).
#    A finished alignment is reused only if every input is a regular file with the recorded sha256, the refmap options
#    are the same and the matrix is still the one that was made (record: align/reads.npy.settings). Hashing the ~8 GB
#    index and lift takes about 4 s from the file cache, 15 s from disk. To compare settings, give each one its own OUT.
REFMAP_OPTS=(-l 19 --ref-prefix=PN40024-T2T_ --lift="$INDEX_DIR/pan.k50_s200.lift" --max-occ=-1
  --ps4g="$A/reads.ps4g" --bin-size=256 --npy="$A/reads.npy" --anchor-dist-npy --anchor-dist-thresh=2000
  --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp --placed-min-chr-agree=1 --exact-min-asm-agree=1
  --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1
  --filter-stats --err-stats --no-tsv)

file_id() {   # label, file -> resolved path, size and sha256 of the file as stored; exit 2 if it is not a regular file
  local sum
  case $2 in -*|/dev/*|/proc/*)
    echo "STOP: $1 '$2' is a stream or an option, not a file. Save it to a file first (a file name starting with -: ./$2)." >&2; exit 2;; esac
  [ -f "$2" ] || { echo "STOP: $1 '$2' is not a regular file (missing, a directory or a pipe)." >&2; exit 2; }
  sum=$(sha256sum < "$2") && [ -n "$sum" ] || { echo "STOP: cannot compute the sha256 of $1 '$2'." >&2; exit 2; }
  echo "$1: $(readlink -f "$2") ($(($(wc -c < "$2"))) bytes, sha256 ${sum%% *})"
}
align_settings() {   # everything that decides the matrix; -M and -t are left out: they do not change the output
  local bin; bin=$(command -v "$RB3" || true)
  file_id binary "${bin:-$RB3}"
  echo "binary version: $("$RB3" version 2>&1 | head -1 || true)"
  # the files refmap opens with these options, besides the reads
  file_id index "$INDEX_DIR/pan.fmd"
  file_id "index .ssa" "$INDEX_DIR/pan.fmd.ssa"
  file_id "index .len.gz" "$INDEX_DIR/pan.fmd.len.gz"
  file_id lift "$INDEX_DIR/pan.k50_s200.lift"
  file_id reads "$READS"
  local o
  for o in "${REFMAP_OPTS[@]}"; do     # output files by name only, so a moved OUT still matches
    case $o in --ps4g=*|--npy=*) o="${o%%=*}=${o##*/}";; --lift=*) o="--lift=<lift>";; esac
    echo "refmap option: $o"
  done
}
align_outputs() {    # the files step 2 reads: changed ones (another refmap run in this folder) are not reused either
  local f; for f in reads.npy reads.npy.bins.tsv reads.npy.gametes.tsv; do file_id "output $f" "$A/$f"; done
}
for v in $(compgen -e RB3_ || true); do unset "$v"; done      # refmap's debug switches: never part of a standard run
FORMAT="format: 3 (inputs and outputs by sha256)"
INCOMPLETE="incomplete: refmap has not finished"
SETTINGS=$A/reads.npy.settings
NOW=$(align_settings)        # stops here if an input is missing or a stream, also when a matrix exists
if [ ! -s "$A/reads.npy" ] || grep -qxF "$INCOMPLETE" "$SETTINGS" 2> /dev/null; then
  for f in "$D"/*.imputed.bed "$D"/*/"$SAMPLE"/calls.tsv; do
    if [ -e "$f" ]; then
      echo "STOP: $D has results of an earlier alignment ($f) but not that alignment. Use a fresh OUT, or remove $D." >&2; exit 3
    fi
  done
  echo "$INCOMPLETE" > "$SETTINGS"            # stays if refmap fails or is interrupted: the next run then aligns again
  "$RB3" refmap -M -t "$THREADS" "${REFMAP_OPTS[@]}" "$INDEX_DIR/pan.fmd" "$READS" 2> "$A/refmap.log"
  AFTER=$(align_settings)                     # an input replaced while refmap ran: we cannot know which one it read
  if ! DIFF=$(diff <(printf '%s\n' "$NOW") <(printf '%s\n' "$AFTER")); then
    { echo "STOP: an input changed while refmap was running (< before, > after); this alignment is not used:"
      printf '%s\n' "$DIFF" | grep '^[<>]'
      echo "Run again when the files are final."; } >&2
    exit 3
  fi
  OUTPUTS=$(align_outputs)
  printf '%s\n' "$FORMAT" "$NOW" "$OUTPUTS" > "$SETTINGS"
else
  OUTPUTS=$(align_outputs)
  if ! grep -qxF "$FORMAT" "$SETTINGS" 2> /dev/null; then      # no record, or one of an earlier format
    if [ "$ACCEPT_ALIGNMENT" != 1 ]; then
      { echo "STOP: $A/reads.npy exists but has no complete record of its alignment settings (made by an earlier version"
        echo "of this script, or by hand), so it cannot be checked against the current settings."
        echo "Use a fresh OUT, or remove $D to start again. If you know it was made with the current settings, run once"
        echo "with ACCEPT_ALIGNMENT=1: it is then reused and the current settings are recorded for it."; } >&2
      exit 3
    fi
    printf '%s\n' "# accepted with ACCEPT_ALIGNMENT=1, not checked: the settings below are those of the accepting run" \
      "$FORMAT" "$NOW" "$OUTPUTS" > "$SETTINGS"
    echo "reusing $A/reads.npy, accepted without a check (ACCEPT_ALIGNMENT=1)"
  elif ! DIFF=$(diff <(grep -v '^#' "$SETTINGS") <(printf '%s\n' "$FORMAT" "$NOW" "$OUTPUTS")); then
    { echo "STOP: $A/reads.npy does not match this run (< recorded, > now):"
      printf '%s\n' "$DIFF" | grep '^[<>]'
      echo "Use a fresh OUT for this run (each comparison needs its own output folder), or remove $D to start again."; } >&2
    exit 3
  else
    echo "reusing $A/reads.npy (same alignment settings)"
  fi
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

# 5. one BED for the sample (header once, chromosomes in order). Only the chromosomes this decode called, as listed in its
#    summary: bed/ can still hold a file of an earlier run. The final name appears only when the BED is complete
BED=$D/${SAMPLE}.${MODEL}.imputed.bed
CHROMS=$(sed -n 's/^\(.*\): [0-9,]* rows called, .*/\1/p' "$P/decode_summary.txt" | LC_ALL=C sort)
[ -n "$CHROMS" ] || { echo "STOP: no chromosome was called ($P/decode_summary.txt)" >&2; exit 1; }
first=1; : > "$BED.tmp"
for c in $CHROMS; do
  f=$P/bed/${SAMPLE}_${c}_imputed.bed
  if [ $first = 1 ]; then cat "$f" >> "$BED.tmp"; first=0; else tail -n +2 "$f" >> "$BED.tmp"; fi
done
mv "$BED.tmp" "$BED"
echo "$SAMPLE $MODEL ($DEVICE): $(head -1 "$P/decode_summary.txt"); BED $BED ($(($(wc -l < "$BED") - 1)) segments)"
grep '^decode:' "$P/decode_summary.txt" || true
echo "md5 reads.npy $(md5sum < "$A/reads.npy" | cut -c1-32)  calls.tsv $(md5sum < "$P/calls.tsv" | cut -c1-32)  BED $(md5sum < "$BED" | cut -c1-32)"
