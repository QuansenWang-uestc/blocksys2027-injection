#!/bin/bash
# Replacement driver for run_rn.sh (started 14:58 after the held-out sets appeared): waits for the running
# synth_train extraction, then synth_val extraction (2 processes) -> 5 seeds trained in parallel -> scores for the
# 6 dev sets + 3 held-out sets (3 processes, sets split across them; scores only).  GPU from CUDA_VISIBLE_DEVICES.
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1
until [ -f cache_r3/rn_feats/synth_train/DONE ]; do sleep 30; done
s=synth_val
if [ ! -f cache_r3/rn_feats/$s/DONE ]; then
  $PY code/r3/attn/rn_extract.py --set $s --part 0 --nparts 2 > logs/attn_rn_extract_${s}_p0.log 2>&1 &
  $PY code/r3/attn/rn_extract.py --set $s --part 1 --nparts 2 > logs/attn_rn_extract_${s}_p1.log 2>&1 &
  wait
  [ -f cache_r3/rn_feats/$s/DONE ] || { echo EXTRACT_FAILED $s; exit 1; }
fi
for sd in 0 1 2 3 4; do
  [ -f cache_r3/rn_ckpt/rn_s$sd.pt ] || $PY code/r3/attn/rn_train.py --seeds $sd > logs/attn_rn_train_s$sd.log 2>&1 &
done
wait
for sd in 0 1 2 3 4; do [ -f cache_r3/rn_ckpt/rn_s$sd.pt ] || { echo TRAIN_FAILED $sd; exit 1; }; done
echo TRAIN_DONE
$PY code/r3/attn/rn_score.py --sets agentdojo ho_opi > logs/attn_rn_score_a.log 2>&1 &
$PY code/r3/attn/rn_score.py --sets synth_val synth_test bipia_dev ho_sep > logs/attn_rn_score_b.log 2>&1 &
$PY code/r3/attn/rn_score.py --sets bipia_test injecagent_test ho_llmail > logs/attn_rn_score_c.log 2>&1 &
wait
echo RN_DONE
