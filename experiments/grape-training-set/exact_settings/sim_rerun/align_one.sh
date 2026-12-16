#!/usr/bin/env bash
# Our standard grape refmap (inference: no --label-bed).  align_one.sh READS.fa.gz OUT_DIR [THREADS] [MODE]
# MODE: standard (default) | std_l31_occ0 (standard but -l and --max-occ left at program defaults) | defaults (only required options) | l19 (defaults + -l 19) | maxocc (defaults + --max-occ=-1) | maxocc_l19 (+ -l 19) | std_l31 (standard but -l at default 31) | nolocal (standard minus the 3 lift-local/chain options) | nofilt (standard minus the 5 read filters and 2 error-filter options)
set -euo pipefail
READS=$1; OUT=$2; T=${3:-8}; MODE=${4:-standard}
RB3=${RB3:-/workdir/zrm22/HackathonJun2026/ropebwt_refMap/ropebwt3-phg/.claude/worktrees/develop-build/ropebwt3}
IDX=${GRAPE_IDX:-/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/Vitis_subset_index}
mkdir -p "$OUT"
REQ=(--ref-prefix=PN40024-T2T_ --lift="$IDX/pan.k50_s200.lift" --ps4g="$OUT/reads.ps4g" --npy="$OUT/reads.npy" --anchor-dist-npy)
case $MODE in
  standard) OPT=(-M -t "$T" -l 19 --ref-prefix=PN40024-T2T_ --lift="$IDX/pan.k50_s200.lift" --max-occ=-1
      --ps4g="$OUT/reads.ps4g" --bin-size=256 --npy="$OUT/reads.npy" --anchor-dist-npy --anchor-dist-thresh=2000
      --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp --placed-min-chr-agree=1 --exact-min-asm-agree=1
      --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1
      --filter-stats --err-stats) ;;
  std_l31_occ0) OPT=(-M -t "$T" --ref-prefix=PN40024-T2T_ --lift="$IDX/pan.k50_s200.lift"
      --ps4g="$OUT/reads.ps4g" --bin-size=256 --npy="$OUT/reads.npy" --anchor-dist-npy --anchor-dist-thresh=2000
      --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp --placed-min-chr-agree=1 --exact-min-asm-agree=1
      --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1
      --filter-stats --err-stats) ;;
  nolocal)  OPT=(-M -t "$T" -l 19 --ref-prefix=PN40024-T2T_ --lift="$IDX/pan.k50_s200.lift" --max-occ=-1
      --ps4g="$OUT/reads.ps4g" --bin-size=256 --npy="$OUT/reads.npy" --anchor-dist-npy --anchor-dist-thresh=2000
      --placed-min-chr-agree=1 --exact-min-asm-agree=1
      --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1
      --filter-stats --err-stats) ;;
  nofilt)   OPT=(-M -t "$T" -l 19 --ref-prefix=PN40024-T2T_ --lift="$IDX/pan.k50_s200.lift" --max-occ=-1
      --ps4g="$OUT/reads.ps4g" --bin-size=256 --npy="$OUT/reads.npy" --anchor-dist-npy --anchor-dist-thresh=2000
      --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp) ;;
  defaults) OPT=(-M -t "$T" "${REQ[@]}") ;;
  l19)      OPT=(-M -t "$T" -l 19 "${REQ[@]}") ;;
  maxocc)   OPT=(-M -t "$T" --max-occ=-1 "${REQ[@]}") ;;
  maxocc_l19) OPT=(-M -t "$T" --max-occ=-1 -l 19 "${REQ[@]}") ;;
  std_l31)  OPT=(-M -t "$T" --ref-prefix=PN40024-T2T_ --lift="$IDX/pan.k50_s200.lift" --max-occ=-1
      --ps4g="$OUT/reads.ps4g" --bin-size=256 --npy="$OUT/reads.npy" --anchor-dist-npy --anchor-dist-thresh=2000
      --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp --placed-min-chr-agree=1 --exact-min-asm-agree=1
      --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1
      --filter-stats --err-stats) ;;
  *) echo "bad mode $MODE" >&2; exit 2 ;;
esac
"$RB3" refmap "${OPT[@]}" "$IDX/pan.fmd" "$READS" 2> "$OUT/refmap.log" | gzip -1 > "$OUT/refmap.tsv.gz"
