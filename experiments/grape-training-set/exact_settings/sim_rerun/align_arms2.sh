#!/usr/bin/env bash
# defaults ladder on the Y52212315 family (maxocc and defaults: all 20; maxocc_l19 and std_l31: sim00011-sim00020),
# then refmap thread-count determinism on one sample
set -uo pipefail
G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape; E=$G/simulated_rhampSeq_results/exact_settings
fam=test_F235xDVIT2027xY52212315_F2
run() { mode=$1; shift; for s in "$@"; do
    o=$E/arms/align_$mode/$fam/$s; grep -q 'Real time' $o/refmap.log 2>/dev/null && continue
    $E/scripts/align_one.sh $G/simulated_rhampSeq/$fam/simulated/simulated/$s/reads.fa.gz $o 8 $mode || echo FAIL $mode $s
  done; echo "done $mode"; }
ALL=$(seq -f 'sim%05g' 1 20); HALF=$(seq -f 'sim%05g' 11 20)
run maxocc_l19 $HALF
run maxocc $ALL
run defaults $ALL
run std_l31 $HALF
s=sim00002
for t in 1 4 8; do $E/scripts/align_one.sh $G/simulated_rhampSeq/$fam/simulated/simulated/$s/reads.fa.gz $E/determinism/t$t/$fam/$s $t standard; done
touch $E/logs/align_arms.done
