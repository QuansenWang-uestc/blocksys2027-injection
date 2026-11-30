#!/bin/sh
cd ./code/r8
export HF_HOME=$LOCAL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
GP=$LOCAL_PATH
nice -n 10 $LOCAL_PATH $GP adaptive_r8b.py 2>&1 | grep --line-buffered -v -i warn
