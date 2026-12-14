#!/usr/bin/env bash
# Pause new individuals (touch PAUSE_FILE) while other users' processes use more than HIGH cores; resume below LOW.
#   load_watchdog.sh PAUSE_FILE STOP_FILE [HIGH=12] [LOW=6] ; exits when STOP_FILE exists. Logs to stdout.
PAUSE=$1; STOP=$2; HIGH=${3:-12}; LOW=${4:-6}; ME=$(id -un)
while [ ! -e "$STOP" ]; do
  other=$(ps -eo user=,pcpu= | awk -v me="$ME" '$1!=me {s+=$2} END {printf "%d", s/100}')
  if [ "$other" -ge "$HIGH" ] && [ ! -e "$PAUSE" ]; then touch "$PAUSE"; echo "$(date +%T) other users ~${other} cores: pausing"; fi
  if [ "$other" -le "$LOW" ] && [ -e "$PAUSE" ]; then rm -f "$PAUSE"; echo "$(date +%T) other users ~${other} cores: resuming"; fi
  sleep 120
done
rm -f "$PAUSE"
