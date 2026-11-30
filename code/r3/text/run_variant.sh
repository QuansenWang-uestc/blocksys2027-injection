#!/bin/bash
# usage: run_variant.sh <tok|task>   (run on mus1 after sourcing env.sh, CUDA_VISIBLE_DEVICES set)
# 1) seed-0 grid on synth_val+bipia_dev, 2) train seeds 0-4 with the selected (lr, epochs), 3) score all dev sets.
set -e
V=$1; cd $B5/code/r3/text; export PYTHONPATH=$B5/pydeps_text:$PYTHONPATH
$PY deberta_tok.py select --variant $V
BEST=$($PY -c "import json;d=json.load(open('$B5/results/r3/text_logs/select_$V.json'));b=max(d,key=lambda k:d[k]['macro']);print(b)")
LR=$(echo $BEST | sed -E 's/lr([^_]+)_ep.*/\1/'); EP=$(echo $BEST | sed -E 's/.*_ep//')
echo "selected $BEST lr=$LR ep=$EP"
for S in 0 1 2 3 4; do
  $PY deberta_tok.py train --variant $V --seed $S --lr $LR --epochs $EP
  $PY deberta_tok.py score --variant $V --seed $S
done
echo DONE_$V
