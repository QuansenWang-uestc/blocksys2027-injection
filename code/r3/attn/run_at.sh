#!/bin/bash
# Attention Tracker: head selection on synth_train, then scores for the given sets (default: all dev sets).
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1
SETS=${SETS:-"synth_val bipia_dev synth_test bipia_test agentdojo injecagent_test"}
[ -f results/r3/scores/attn_tracker_heads.json ] || $PY code/r3/attn/attn_tracker.py --mode select || exit 1
$PY code/r3/attn/attn_tracker.py --mode score --sets $SETS && echo AT_DONE
