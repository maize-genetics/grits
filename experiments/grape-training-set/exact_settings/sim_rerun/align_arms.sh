#!/usr/bin/env bash
# defaults arms on the Y52212315 family, then refmap thread-count determinism on one sample
set -uo pipefail
G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape; E=$G/simulated_rhampSeq_results/exact_settings
fam=test_F235xDVIT2027xY52212315_F2
for mode in maxocc maxocc_l19 std_l31 defaults; do
  for i in $(seq -w 1 20); do s=sim000$i
    o=$E/arms/align_$mode/$fam/$s; grep -q 'Real time' $o/refmap.log 2>/dev/null && continue
    $E/scripts/align_one.sh $G/simulated_rhampSeq/$fam/simulated/simulated/$s/reads.fa.gz $E/arms/align_$mode/$fam/$s 8 $mode || echo FAIL $mode $s
  done; echo "done $mode"
done
s=sim00002
for t in 1 4 8; do $E/scripts/align_one.sh $G/simulated_rhampSeq/$fam/simulated/simulated/$s/reads.fa.gz $E/determinism/t$t/$fam/$s $t standard; done
touch $E/logs/align_arms.done
