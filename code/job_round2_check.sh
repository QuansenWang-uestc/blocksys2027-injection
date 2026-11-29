#!/usr/bin/env bash
# Round 2: reproducibility check of the exact round-1 forward path () vs use_cache=False, 6 items each,
# against stored round-1 records. Check outputs (_limit6 dirs) are deleted between runs.
cd /home/zyc/auto/research/2026-11-19_blocksys27_injection
export HF_HOME=/home/zyc/workspace/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TORCH_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
echo "GPU_START $(date '+%F %T') job_round2_check" >> logs/gpu_account.txt
P3=results/probes/phi35_smp_final.pt; Q3=results/probes/qwen3b_smp_final.pt
D1=$(ls -d results/cache/phi35_bipia_dev_eval_*_limit6); D2=$(ls -d results/cache/qwen3b_synth_test_eval_*_limit6)
for R in 1 2; do
  rm -rf $D1 $D2
  $PY code/extract.py --model phi35 --set bipia_dev --mode eval --probes $P3 --limit 6 --shard 6  && $PY code/check_lowmem.py phi35 bipia_dev $P3 6
  $PY code/extract.py --model qwen3b --set synth_test --mode eval --probes $Q3 --limit 6 --shard 6  && $PY code/check_lowmem.py qwen3b synth_test $Q3 6
done
rm -rf $D1 $D2
echo "GPU_END $(date '+%F %T') job_round2_check" >> logs/gpu_account.txt
echo JOBDONE > logs/job_round2_check.DONE
