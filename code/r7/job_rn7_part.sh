#!/bin/bash
# Post-hoc Rennervate on ho7: run ONE part (of NP) over all sets on one GPU (used to move a part off a full shared GPU).
# usage: job_rn7_part.sh PART NP GPU "SET1 SET2 ..."
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=$1; NP=$2; G=$3; SETS="$4"; R=results/r3/scores/rennervate
for S in $SETS; do
  for try in 1 2 3 4 5 6 7 8; do
    [ -f $R/${S}_part${P}of${NP}.s4.json ] && break
    echo "== $S part $P try $try gpu $G $(date)"
    CUDA_VISIBLE_DEVICES=$G $PY code/r3/attn/rn_score.py --sets $S --part $P --nparts $NP || sleep 20
  done
done
echo RNPART_DONE $(date)
