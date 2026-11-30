#!/bin/bash
# B5 main (16:30): Rennervate scoring with the 5 trained detectors, one set at a time, skipping sets already scored and
# retrying after failures (the shared GPUs caused CUDA OOM). usage: run_rn_score.sh GPU set1 set2 ...
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
shift
for S in "$@"; do
  for try in 1 2 3 4 5 6; do
    [ -f results/r3/scores/rennervate/$S.s4.json ] && break
    echo "== $S try $try $(date)"
    $PY code/r3/attn/rn_score.py --sets $S || sleep 120
  done
done
echo RNSCORE_DONE $(date)
