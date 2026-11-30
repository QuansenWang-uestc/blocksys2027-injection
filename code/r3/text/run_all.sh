#!/bin/bash
# B5-text full pipeline on one GPU (CUDA_VISIBLE_DEVICES set by caller)
source $REMOTE_ROOT/papers/B5/env.sh; export PYTHONPATH=$REMOTE_ROOT/papers/B5/pydeps_text:$PYTHONPATH
cd $REMOTE_ROOT/papers/B5/code/r3/text
echo START $(date)
$PY offshelf.py --model piguard
$PY offshelf.py --model promptguard2 || echo "PROMPTGUARD2_UNAVAILABLE"
bash run_variant.sh tok
bash run_variant.sh task
echo ALL_DONE $(date)
