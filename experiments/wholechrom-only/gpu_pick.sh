#!/usr/bin/env bash
# Guarded GPU picker (from grape-wgs-sim/gpu_pick.sh + a free-memory rule). Prints a GPU index that has NO compute
# process of another user AND at least NEED_GB + 20 GB free (20 GB headroom for our other jobs); prefers the order
# given. Waits (re-checking every 60 s) otherwise; logs each check (full nvidia-smi + owners) to stderr.
#   GPU=$(NEED_GB=25 gpu_pick.sh [ORDER...]) || exit 1
set -uo pipefail
need=${NEED_GB:-25}; order=${*:-0 1}
while :; do
  nvidia-smi >&2
  for g in $order; do
    uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$g" '$1==g{print $2}')
    bad=0
    while IFS=', ' read -r u pid mem; do
      [ "$u" = "$uuid" ] || continue
      owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
      echo "gpu$g pid $pid owner ${owner:-?} $mem" >&2
      [ -n "$owner" ] && [ "$owner" != "$USER" ] && bad=1
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader)
    free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v g="$g" '$1==g{print int($2/1024)}')
    echo "gpu$g other-user=$bad free=${free}GB need=$((need + 20))GB $(date)" >&2
    if [ "$bad" = 0 ] && [ "$free" -ge $((need + 20)) ]; then echo "$g"; exit 0; fi
  done
  echo "gpu_pick: no GPU in [$order] passes, waiting $(date)" >&2
  sleep 60
done
