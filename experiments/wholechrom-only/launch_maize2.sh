#!/usr/bin/env bash
# remaining maize arms with a GPU preference each (the guarded picker still checks every launch)
H=$(dirname "$(readlink -f "$0")")
P=/local/workdir/zrm22/HackathonJun2026/grits_workdir/scratch/wholechrom_only/maize_pids.txt
for x in "WCPL 0.1 1 0" "OLD 1.0 1 0" "WCP 1.0 1 0" "WCN 1.0 0 1" "WCPL 1.0 0 1"; do set -- $x
  GPUS="$3 $4" SW=1 T=2 nohup bash $H/run_maize_arm.sh $1 $2 > /dev/null 2>&1 &
  echo $! >> $P
  sleep 150
done
