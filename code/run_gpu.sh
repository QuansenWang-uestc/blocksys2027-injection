#!/usr/bin/env bash
# usage: run_gpu.sh <args to extract.py or other gpu script>
cd /home/zyc/auto/research/2026-11-19_blocksys27_injection
export HF_HOME=/home/zyc/workspace/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TORCH_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
exec nice -n 10 /home/zyc/auto/research/_shared/gpu_run.sh $PY "$@"
