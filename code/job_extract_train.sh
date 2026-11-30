#!/usr/bin/env bash
# one GPU-lock hold: smoke test, then full train-mode extraction for a model
cd .
export HF_HOME=$LOCAL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TORCH_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
PY=$LOCAL_PATH
M=$1
$PY code/extract.py --model $M --set synth_train --mode train --limit 6 --shard 6 || exit 1
$PY code/extract.py --model $M --set synth_train --mode train --max_minutes 25
