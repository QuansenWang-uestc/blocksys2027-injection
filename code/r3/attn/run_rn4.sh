#!/bin/bash
# Driver 4 (B5 main, 15:45, after the host restart stopped the helper agent): seeds 0 and 2 of run_rn3.sh died with CUDA
# OOM on GPU 7 (shared with the Attention Tracker suffix-set run). Retrain them on GPU 5 (deterministic seeds, same code),
# wait for run_rn3.sh to exit, and if it exited without scoring (TRAIN_FAILED), run its scoring step on GPU 7.
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1
for sd in 0 2; do
  [ -f cache_r3/rn_ckpt/rn_s$sd.pt ] || CUDA_VISIBLE_DEVICES=5 $PY code/r3/attn/rn_train.py --seeds $sd > logs/attn_rn_train_s${sd}b.log 2>&1 &
done
wait
for sd in 0 1 2 3 4; do until [ -f cache_r3/rn_ckpt/rn_s$sd.pt ] || ! pgrep -f "rn_train.py --seeds $sd" > /dev/null; do sleep 30; done; done
echo "TRAIN_CHECK $(ls cache_r3/rn_ckpt/) $(date)"
while pgrep -f run_rn3.sh > /dev/null; do sleep 30; done
if [ ! -f results/r3/scores/rennervate/ho_llmail.s4.json ]; then
  export CUDA_VISIBLE_DEVICES=7
  $PY code/r3/attn/rn_score.py --sets agentdojo ho_opi > logs/attn_rn_score_a.log 2>&1 &
  $PY code/r3/attn/rn_score.py --sets synth_val synth_test bipia_dev ho_sep > logs/attn_rn_score_b.log 2>&1 &
  $PY code/r3/attn/rn_score.py --sets bipia_test injecagent_test ho_llmail injecagent_clean > logs/attn_rn_score_c.log 2>&1 &
  wait
fi
echo RN4_DONE $(date)
