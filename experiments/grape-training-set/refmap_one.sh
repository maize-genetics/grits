#!/usr/bin/env bash
# refmap one simulated individual with the pilot's exact options (+ --ps4g-per-read for row provenance).
#   refmap_one.sh READS.fa TRUTH.bed OUT_DIR THREADS
# Writes OUT_DIR/{reads.npy,reads.npy.bins.tsv,reads.npy.gametes.tsv,reads.npy.layout.tsv,reads.ps4g,
#                 perread.tsv.gz,refmap.tsv.gz,refmap.log}
set -euo pipefail
READS=$1; BED=$2; OUT=$3; T=${4:-4}
RB3=${RB3:-/workdir/zrm22/HackathonJun2026/ropebwt_refMap/ropebwt3-phg/.claude/worktrees/develop-build/ropebwt3}
IDX=${GRAPE_IDX:-/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/Vitis_subset_index}
mkdir -p "$OUT"
"$RB3" refmap -M -t "$T" -l 19 --ref-prefix=PN40024-T2T_ --lift="$IDX/pan.k50_s200.lift" --max-occ=-1 \
  --ps4g="$OUT/reads.ps4g" --bin-size=256 --npy="$OUT/reads.npy" --anchor-dist-npy --anchor-dist-thresh=2000 \
  --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp --placed-min-chr-agree=1 --exact-min-asm-agree=1 \
  --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1 \
  --filter-stats --err-stats --label-bed="$BED" ${PERREAD:+--ps4g-per-read="$OUT/perread.tsv"} \
  "$IDX/pan.fmd" "$READS" 2> "$OUT/refmap.log" | gzip -1 > "$OUT/refmap.tsv.gz"
if [ -n "${PERREAD:-}" ]; then gzip -1 -f "$OUT/perread.tsv"; fi
