#!/bin/bash
# exit 1 (and print the process) if any process owned by a user other than $USER is on GPU 1
bad=0
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1); do
  u=$(ps -o user= -p $pid 2>/dev/null | tr -d ' ')
  if [ -n "$u" ] && [ "$u" != "$USER" ]; then echo "GPU 1 busy: $(ps -o user=,pid=,args= -p $pid)"; bad=1; fi
done
exit $bad
