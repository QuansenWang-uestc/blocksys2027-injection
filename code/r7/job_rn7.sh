#!/bin/bash
# Post-hoc (after the single ho7 confirmation): Rennervate scores for the ho7 sets with the trained detectors (5 seeds),
# exactly the Rennervate part of code/r6/job_newset6.sh. Scores only, labels never read (labels exist only locally).
# usage: job_rn7.sh "SET1 SET2 ..." "GPU_RN0 GPU_RN1 ..."
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SETS="$1"; GR=($2); NP=${#GR[@]}
R=results/r3/scores/rennervate
for ((P=0; P<NP; P++)); do
  G=${GR[$P]}
  (
    for S in $SETS; do
      for try in 1 2 3 4 5 6 7 8; do
        [ -f $R/${S}_part${P}of${NP}.s4.json ] && break
        echo "== $S part $P try $try $(date)"
        CUDA_VISIBLE_DEVICES=$G $PY code/r3/attn/rn_score.py --sets $S --part $P --nparts $NP || sleep 30
      done
    done
    echo RNPART_DONE $(date)
  ) > logs/r7_rn_part$P.log 2>&1 &
done
wait
for S in $SETS; do $PY code/r3/attn/rn_merge.py $S $NP; done
echo RN7_DONE $(date)
