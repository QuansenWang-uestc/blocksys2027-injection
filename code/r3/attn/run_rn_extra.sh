#!/bin/bash
# Extra Rennervate scoring for sets added after run_rn2.sh started (e.g. injecagent_clean). Waits until training
# is done and at most 2 rn_score processes are running (GPU memory), then scores the given sets.
# Usage: SETS="injecagent_clean" bash run_rn_extra.sh
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1
until grep -q TRAIN_DONE logs/attn_run_rn2.log; do sleep 30; done
sleep 120
until [ "$(pgrep -fc 'code/r3/attn/rn_score.py')" -le 2 ]; do sleep 30; done
$PY code/r3/attn/rn_score.py --sets $SETS && echo RN_EXTRA_DONE
