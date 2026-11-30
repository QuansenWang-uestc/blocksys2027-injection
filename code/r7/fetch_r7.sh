#!/bin/sh
# Round 7: copy the ho6 extraction caches and helper scores from mus1 into results/r7 (scores only; no labels on mus1)
cd .
B5=$REMOTE_ROOT/papers/B5
mkdir -p results/r7/cache_base results/r7/cache results/r7/scores
rsync -a "mus1:$B5/results/r3/cache_base/qwen3b_ho7_*" results/r7/cache_base/
rsync -a "mus1:$B5/results/r3/cache/qwen3b_ho7_*" results/r7/cache/
rsync -a --include='*/' --include='ho7_*' --exclude='*' mus1:$B5/results/r3/scores/ results/r7/scores/
rsync -a "mus1:$B5/logs/r7_*" logs/
