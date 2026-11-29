#!/usr/bin/env bash
# CPU-only: final analysis for every monitor whose test caches are complete, then numbers, figures, PDF.
cd /home/zyc/auto/research/2026-11-19_blocksys27_injection
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
P=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
for M in "$@"; do
  if [ "$M" != "qwen3b" ]; then nice -n 10 $P code/select_layers.py $M || exit 1; fi
  nice -n 10 $P code/final_analysis.py $M > logs/final_analysis_$M.log 2>&1 || { tail -n 20 logs/final_analysis_$M.log; exit 1; }
  tail -n 14 logs/final_analysis_$M.log
done
