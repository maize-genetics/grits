#!/bin/bash
# Byte comparison of the posterior-on re-decodes (crossover_decode.py) with the existing call folders (calls.tsv and bed/).
#   crossover_identity_check.sh LIST [LIST ...]      LIST lines "IN_DIR<TAB>OUT_DIR" as given to crossover_decode.py
for l in "$@"; do
  while IFS=$'\t' read -r in out; do
    [ -f "$in/calls.tsv" ] || { echo -e "no_existing_calls\t$out"; continue; }
    if cmp -s "$in/calls.tsv" "$out/calls.tsv" && diff -rq "$in/bed" "$out/bed" > /dev/null; then echo -e "identical\t$out"; else echo -e "DIFFERENT\t$out"; fi
  done < "$l"
done
