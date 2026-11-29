#!/usr/bin/env bash
# one-time confirmatory test analysis per monitor (refuses to run twice; see final_analysis.guard)
cd /home/zyc/auto/research/2026-11-19_blocksys27_injection
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
P=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
for M in "$@"; do
  echo "START $(date '+%F %T') $M" >> logs/final_analysis_runs.txt
  nice -n 10 $P code/final_analysis.py $M > logs/final_analysis_$M.log 2>&1
  echo "END $(date '+%F %T') $M exit=$?" >> logs/final_analysis_runs.txt
done
echo done > logs/run_final_$(echo "$@" | tr ' ' '_').DONE
