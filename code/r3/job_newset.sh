#!/bin/bash
# Score one new item set with every method on mus1 (B5 main; used for ho_adojo_live). Scores only, labels never read.
# usage: job_newset.sh SET GPU_A GPU_B   (GPU_A: monitor extraction + Attention Tracker + Rennervate; GPU_B: text models)
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1
S=$1; GA=$2; GB=$3
(
  export CUDA_VISIBLE_DEVICES=$GB PYTHONPATH=$B5/pydeps_text:$PYTHONPATH
  cd $B5/code/r3/text
  $PY offshelf.py --model piguard --sets $S
  for V in tok task; do for SD in 0 1 2 3 4; do $PY deberta_tok.py score --variant $V --seed $SD --sets $S; done; done
  echo TEXT_DONE $(date)
) > logs/newset_${S}_text.log 2>&1 &
(
  SETS=$S bash code/r3/job_mus1_extract.sh $GA base
  SETS=$S bash code/r3/job_mus1_extract.sh $GA r3
  export CUDA_VISIBLE_DEVICES=$GA
  $PY code/r3/attn/attn_tracker.py --mode score --sets $S
  $PY code/r3/attn/rn_score.py --sets $S
  echo MON_DONE $(date)
) > logs/newset_${S}_mon.log 2>&1 &
wait
echo NEWSET_DONE $S $(date)
