#!/usr/bin/env bash
H=$(dirname "$(readlink -f "$0")")
for x in "WCP out" "WCN out" "WCP mix" "WCN mix" "WCP idx" "WCN idx"; do set -- $x
  SCOPE=$2 EXTRA=--skip-existing LOGSUF=_$2 GPUS="${G:-1 0}" SW=1 T=2 NEED_GB=35 nohup bash $H/run_maize_arm.sh $1 1.0 > /dev/null 2>&1 &
  sleep 150
done
