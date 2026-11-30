#!/bin/bash
# Score all B5-text methods on the held-out sets (scores only; no labels or metrics are read).
# usage: run_ho.sh [set ...]   default: every data/built/ho_*.jsonl present. Needs trained checkpoints in $B5/ckpt/r3_text.
source $REMOTE_ROOT/papers/B5/env.sh; export PYTHONPATH=$B5/pydeps_text:$PYTHONPATH
cd $B5/code/r3/text
if [ $# -gt 0 ]; then SETS="$@"; else SETS=$(cd $B5/data/built && ls ho_*.jsonl | sed 's/\.jsonl$//' | tr '\n' ' '); fi
echo "HO_START $(date) sets: $SETS"
$PY offshelf.py --model piguard --sets $SETS
for V in tok task; do for S in 0 1 2 3 4; do
  $PY deberta_tok.py score --variant $V --seed $S --sets $SETS
done; done
echo "HO_DONE $(date)"
