#!/usr/bin/env bash
# usage: run_gpu.sh <args to extract.py or other gpu script>
cd .
export HF_HOME=$LOCAL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TORCH_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
PY=$LOCAL_PATH
exec nice -n 10 $LOCAL_PATH $PY "$@"
