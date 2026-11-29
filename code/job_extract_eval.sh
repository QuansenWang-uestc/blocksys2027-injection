#!/usr/bin/env bash
# one GPU-lock hold: eval-mode extraction for a model, probe file and list of sets
cd /home/zyc/auto/research/2026-11-19_blocksys27_injection
export HF_HOME=/home/zyc/workspace/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TORCH_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
M=$1; PROBES=$2; shift 2
for S in "$@"; do
  $PY code/extract.py --model $M --set $S --mode eval --probes $PROBES --max_minutes 25 || exit 1
done
