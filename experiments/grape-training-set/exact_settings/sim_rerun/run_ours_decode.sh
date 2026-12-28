#!/usr/bin/env bash
E=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/simulated_rhampSeq_results/exact_settings; G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape
while read fam s; do $E/scripts/prep_one.sh $E/align_ours/$fam/$s $E/calls_our_aln/grape_v1_all61/$fam/$s grape61 $fam || echo FAIL $fam $s; done < $G/simulated_rhampSeq_results/tasks.txt
touch $E/logs/prep_ours_grape.done
cat $E/logs/maize_ours_tasks.txt | xargs -P 4 -L 1 sh -c 'REPO=$4 '$E'/scripts/maize_task.sh $0 $1 $2 $3' > $E/logs/maize_ours.log 2>&1
touch $E/logs/maize_ours.done
