#!/bin/bash
# Round 4 (23:00): like job_newset.sh, but Rennervate is split into 2 parts on two more GPUs (rn_merge.py merges).
# Scores only, labels never read. usage: job_newset2.sh SET GPU_MON GPU_RN0 GPU_RN1 GPU_TEXT
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$1; GM=$2; G0=$3; G1=$4; GT=$5
R=results/r3/scores/rennervate
(
  export CUDA_VISIBLE_DEVICES=$GT PYTHONPATH=$B5/pydeps_text:$PYTHONPATH
  cd $B5/code/r3/text
  $PY offshelf.py --model piguard --sets $S
  for V in tok task; do for SD in 0 1 2 3 4; do $PY deberta_tok.py score --variant $V --seed $SD --sets $S; done; done
  echo TEXT_DONE $(date)
) > logs/newset_${S}_text.log 2>&1 &
(
  SETS=$S bash code/r3/job_mus1_extract.sh $GM base
  SETS=$S bash code/r3/job_mus1_extract.sh $GM r3
  CUDA_VISIBLE_DEVICES=$GM $PY code/r3/attn/attn_tracker.py --mode score --sets $S
  echo MON_DONE $(date)
) > logs/newset_${S}_mon.log 2>&1 &
for P in 0 1; do
  G=$G0; [ $P = 1 ] && G=$G1
  (
    for try in 1 2 3 4 5 6 7 8; do
      [ -f $R/${S}_part${P}of2.s4.json ] && break
      echo "== part $P try $try $(date)"
      CUDA_VISIBLE_DEVICES=$G $PY code/r3/attn/rn_score.py --sets $S --part $P --nparts 2 || sleep 60
    done
    echo RNPART_DONE $(date)
  ) > logs/newset_${S}_rn$P.log 2>&1 &
done
wait
[ -f $R/${S}_part0of2.s4.json ] && [ -f $R/${S}_part1of2.s4.json ] && $PY code/r3/attn/rn_merge.py $S 2
echo NEWSET_DONE $S $(date)
