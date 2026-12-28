#!/bin/bash
# model_readme.sh MODEL_DIR "description" "command" "data" [extra notes file]  -> MODEL_DIR/README.md with sha256 of every .ckpt
d=$1 desc=$2 cmd=$3 data=$4 notes=${5:-}
WT=$(cd "$(dirname "$0")/../.." && pwd)
{
echo "# $(basename $d)"; echo; echo "$desc"; echo
echo "**Amplicon-only (rhAmpSeq) grape model, K=61 founders (Vitis_subset_index). Not trained on whole-genome reads.**"; echo
echo "- Code: grits worktree $WT, branch $(git -C $WT branch --show-current), commit $(git -C $WT rev-parse --short HEAD)"
echo "- Data: $data"; echo "- Written: $(date '+%Y-%m-%d %H:%M')"; echo
echo '## Command'; echo; echo '```'; echo "$cmd"; echo '```'; echo
echo '## Checkpoints (sha256)'; echo; echo '```'; (cd $d && find . -name '*.ckpt' | sort | xargs sha256sum); echo '```'
[ -n "$notes" ] && { echo; cat "$notes"; }
} > $d/README.md
echo wrote $d/README.md
