#!/usr/bin/env bash
# re-align the 40 simulated samples with our standard settings, 8 threads, one at a time
set -uo pipefail
G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape; E=$G/simulated_rhampSeq_results/exact_settings
while read fam s; do
  case $fam in *Y52212315*) r=$G/simulated_rhampSeq/$fam/simulated/simulated/$s/reads.fa.gz;; *) r=$G/simulated_rhampSeq/$fam/simulated/$s/reads.fa.gz;; esac
  o=$E/align_ours/$fam/$s
  [ -s $o/reads.npy ] && grep -q 'Real time' $o/refmap.log 2>/dev/null && continue
  $E/scripts/align_one.sh $r $o 8 standard || echo "FAIL $fam $s"
  echo "$fam $s $(tail -1 $o/refmap.log)"
done < $G/simulated_rhampSeq_results/tasks.txt
touch $E/logs/align_all.done
