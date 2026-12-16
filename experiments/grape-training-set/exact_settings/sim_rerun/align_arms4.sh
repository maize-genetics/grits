#!/usr/bin/env bash
# which part of the standard settings matters: drop the lift-local/chain options, or drop the read/error filters (3 samples)
set -uo pipefail
G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape; E=$G/simulated_rhampSeq_results/exact_settings; fam=test_F235xDVIT2027xY52212315_F2
for mode in nolocal nofilt; do for s in sim00012 sim00014 sim00017; do
  $E/scripts/align_one.sh $G/simulated_rhampSeq/$fam/simulated/simulated/$s/reads.fa.gz $E/arms/align_$mode/$fam/$s 8 $mode || echo FAIL $mode $s
done; echo "done $mode"; done
GPU_ONLY=1 $E/scripts/decode_arms.sh nolocal nofilt
touch $E/logs/align_arms4.done
