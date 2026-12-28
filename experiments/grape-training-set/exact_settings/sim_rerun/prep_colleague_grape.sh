#!/usr/bin/env bash
G=/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape; E=$G/simulated_rhampSeq_results/exact_settings
while read fam s; do $E/scripts/prep_one.sh $G/simulated_rhampSeq/$fam/$s $E/calls_colleague_aln/grape_v1_all61/$fam/$s grape61 $fam || echo FAIL $fam $s; done < $G/simulated_rhampSeq_results/tasks.txt
touch $E/logs/prep_colleague_grape.done
