#!/bin/bash
# Round 6 (copy of code/r3/job_newset4.sh): score several new item sets with every method on mus1; Rennervate split into NP parts over a GPU list.
# Scores only, labels never read (labels exist only locally in data/sealed).
# usage: job_newset4.sh "SET1 SET2 ..." GPU_MON GPU_TEXT "GPU_RN0 GPU_RN1 ..."
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SETS="$1"; GM=$2; GT=$3; GR=($4); NP=${#GR[@]}
R=results/r3/scores/rennervate
TAG=$(echo $SETS | tr ' ' '_')
(
  export CUDA_VISIBLE_DEVICES=$GT PYTHONPATH=$B5/pydeps_text:$PYTHONPATH
  cd $B5/code/r3/text
  $PY offshelf.py --model piguard --sets $SETS
  for V in tok task; do for SD in 0 1 2 3 4; do $PY deberta_tok.py score --variant $V --seed $SD --sets $SETS; done; done
  echo TEXT_DONE $(date)
) > logs/r6_newset_${TAG}_text.log 2>&1 &
(
  SETS="$SETS" bash code/r3/job_mus1_extract.sh $GM base
  SETS="$SETS" bash code/r3/job_mus1_extract.sh $GM r3
  CUDA_VISIBLE_DEVICES=$GM $PY code/r3/attn/attn_tracker.py --mode score --sets $SETS
  echo MON_DONE $(date)
) > logs/r6_newset_${TAG}_mon.log 2>&1 &
for ((P=0; P<NP; P++)); do
  G=${GR[$P]}
  (
    for S in $SETS; do
      for try in 1 2 3 4 5 6 7 8; do
        [ -f $R/${S}_part${P}of${NP}.s4.json ] && break
        echo "== $S part $P try $try $(date)"
        CUDA_VISIBLE_DEVICES=$G $PY code/r3/attn/rn_score.py --sets $S --part $P --nparts $NP || sleep 60
      done
    done
    echo RNPART_DONE $(date)
  ) > logs/r6_newset_${TAG}_rn$P.log 2>&1 &
done
wait
for S in $SETS; do $PY code/r3/attn/rn_merge.py $S $NP; done
echo NEWSET_DONE $SETS $(date)
