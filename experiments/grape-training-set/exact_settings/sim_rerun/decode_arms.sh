#!/usr/bin/env bash
# decode the defaults-ladder alignments (Y52212315 family): grape61 on GPU (GPU id from $GPU), maize best25 + parents on CPU
set -uo pipefail
E=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/simulated_rhampSeq_results/exact_settings; W=/local/workdir/zrm22/HackathonJun2026/grits_workdir
fam=test_F235xDVIT2027xY52212315_F2
: > $E/logs/arms_maize_tasks.txt
for a in "$@"; do
  for d in $E/arms/align_$a/$fam/sim*; do s=$(basename $d)
    $E/scripts/prep_one.sh $d $E/arms/calls_$a/grape_v1_all61/$fam/$s grape61 $fam || echo FAIL prep $a $s
    for m in best25 parents; do echo "$d $E/arms/calls_$a/maize_$m/$fam/$s $m $fam $W/grape-wt" >> $E/logs/arms_maize_tasks.txt; done
  done
  $E/scripts/grape_decode_gpu.sh $E/arms/calls_$a/grape_v1_all61 $E/logs/decode_arms_${a}_grape61.log
done
[ -n "${GPU_ONLY:-}" ] && exit 0
cat $E/logs/arms_maize_tasks.txt | xargs -P 4 -L 1 sh -c 'REPO=$4 '$E'/scripts/maize_task.sh $0 $1 $2 $3'
touch $E/logs/decode_arms.done
