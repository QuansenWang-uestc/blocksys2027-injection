#!/bin/sh
# Round 6: copy the ho6 extraction caches and helper scores from mus1 into results/r6 (scores only; no labels on mus1)
cd .
B5=$REMOTE_ROOT/papers/B5
mkdir -p results/r6/cache_base results/r6/cache results/r6/scores
rsync -a "mus1:$B5/results/r3/cache_base/qwen3b_ho6_*" results/r6/cache_base/
rsync -a "mus1:$B5/results/r3/cache/qwen3b_ho6_*" results/r6/cache/
rsync -a --include='*/' --include='ho6_*' --exclude='*' mus1:$B5/results/r3/scores/ results/r6/scores/
rsync -a "mus1:$B5/logs/r6_*" logs/
