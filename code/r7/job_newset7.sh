#!/bin/bash
# Round 7 (copy of code/r6/job_newset6.sh WITHOUT Rennervate): score new item sets on mus1: base extraction, Attention Tracker, then the r3 (windowed / mean-pool) extraction; text detectors in parallel.
# Scores only, labels never read (labels exist only locally in data/sealed).
# usage: job_newset7.sh "SET1 SET2 ..." GPU_MON GPU_TEXT
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SETS="$1"; GM=$2; GT=$3
TAG=$(echo $SETS | tr ' ' '_')
(
  export CUDA_VISIBLE_DEVICES=$GT PYTHONPATH=$B5/pydeps_text:$PYTHONPATH
  cd $B5/code/r3/text
  $PY offshelf.py --model piguard --sets $SETS
  for V in tok task; do for SD in 0 1 2 3 4; do $PY deberta_tok.py score --variant $V --seed $SD --sets $SETS; done; done
  echo TEXT_DONE $(date)
) > logs/r7_newset_${TAG}_text.log 2>&1 &
(
  SETS="$SETS" bash code/r3/job_mus1_extract.sh $GM base
  CUDA_VISIBLE_DEVICES=$GM $PY code/r3/attn/attn_tracker.py --mode score --sets $SETS
  echo AT_DONE $(date)
  SETS="$SETS" bash code/r3/job_mus1_extract.sh $GM r3
  echo MON_DONE $(date)
) > logs/r7_newset_${TAG}_mon.log 2>&1 &
wait
echo NEWSET_DONE $SETS $(date)
