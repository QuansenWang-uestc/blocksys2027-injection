#!/bin/bash
# Driver 3 (15:20): the synth_val extraction part 0 of run_rn2.sh died with CUDA OOM (GPU shared with the long-input
# Attention Tracker suffix run). Re-runs part 0 (deterministic; skips finished shards), waits for synth_val
# features, trains 5 seeds in parallel (while re-running the AT suffix-set scoring, which was stopped to free memory),
# then scores dev + held-out sets with 3 processes.  GPU from CUDA_VISIBLE_DEVICES.
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1
$PY code/r3/attn/rn_extract.py --set synth_val --part 0 --nparts 2 > logs/attn_rn_extract_synth_val_p0b.log 2>&1
until [ -f cache_r3/rn_feats/synth_val/DONE ]; do sleep 30; done
for sd in 0 1 2 3 4; do
  [ -f cache_r3/rn_ckpt/rn_s$sd.pt ] || $PY code/r3/attn/rn_train.py --seeds $sd > logs/attn_rn_train_s$sd.log 2>&1 &
done
( $PY code/r3/attn/attn_tracker.py --mode score --sets synth_test_suf1600 synth_test_suf400 synth_test_suf100 > logs/attn_at_suf.log 2>&1; echo AT_SUF_DONE >> logs/attn_at_suf.log ) &
wait
for sd in 0 1 2 3 4; do [ -f cache_r3/rn_ckpt/rn_s$sd.pt ] || { echo TRAIN_FAILED $sd; exit 1; }; done
echo TRAIN_DONE
$PY code/r3/attn/rn_score.py --sets agentdojo ho_opi > logs/attn_rn_score_a.log 2>&1 &
$PY code/r3/attn/rn_score.py --sets synth_val synth_test bipia_dev ho_sep > logs/attn_rn_score_b.log 2>&1 &
$PY code/r3/attn/rn_score.py --sets bipia_test injecagent_test ho_llmail injecagent_clean > logs/attn_rn_score_c.log 2>&1 &
wait
echo RN_DONE
