#!/usr/bin/env bash
# all maize arms, staggered (the GPU picker sees free memory at launch only)
H=$(dirname "$(readlink -f "$0")")
for D in 0.1 1.0; do for A in OLD WCP WCN WCPL; do
  SW=1 T=2 nohup bash $H/run_maize_arm.sh $A $D > /dev/null 2>&1 &
  echo $! >> /local/workdir/zrm22/HackathonJun2026/grits_workdir/scratch/wholechrom_only/maize_pids.txt
  sleep 120
done; done
wait
