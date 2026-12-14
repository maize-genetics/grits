#!/usr/bin/env bash
# One-line status of the full run: done/failed counts, rate, ETA, load, pause state.
OUT=${1:-/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_full}
done_n=$(ls $OUT/individuals/*/DONE 2>/dev/null | wc -l); fail_n=$(ls $OUT/individuals/*/FAILED 2>/dev/null | wc -l)
start=$(stat -c %Y $OUT/tmp/launch.pid); now=$(date +%s); el=$((now-start))
rate=$(echo "scale=3; $done_n/($el/3600)" | bc 2>/dev/null)
eta=$(echo "scale=1; (5500-$done_n)/($done_n/$el)/3600" | bc 2>/dev/null)
alive=$(kill -0 $(cat $OUT/tmp/launch.pid) 2>/dev/null && echo running || echo STOPPED)
echo "$(date +%T) $alive done=$done_n failed=$fail_n elapsed=$((el/60))min rate=${rate}/h eta=${eta}h load=$(cut -d' ' -f1-3 /proc/loadavg) paused=$([ -e $OUT/tmp/PAUSE ] && echo yes || echo no) disk=$(du -sh $OUT/individuals 2>/dev/null | cut -f1)"
