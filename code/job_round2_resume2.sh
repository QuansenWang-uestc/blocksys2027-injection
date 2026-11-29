#!/usr/bin/env bash
# Round 2 resume #2 (one lock hold, < 30 min): --lean_hs (same computation, fewer stored hidden states).
# (1) bitwise checks on stored round-1 records (phi35 bipia_dev, qwen3b synth_test; 6 items each);
# (2) Phi-3.5 bipia_dev (resume at shard 2), synth_test, bipia_test with the frozen probe file.
cd /home/zyc/auto/research/2026-11-19_blocksys27_injection
export HF_HOME=/home/zyc/workspace/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TORCH_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
echo "GPU_START $(date '+%F %T') job_round2_resume2" >> logs/gpu_account.txt
P3=results/probes/phi35_smp_final.pt; Q3=results/probes/qwen3b_smp_final.pt
rm -rf results/cache/phi35_bipia_dev_eval_*_limit6 results/cache/qwen3b_synth_test_eval_*_limit6
$PY code/extract.py --model phi35 --set bipia_dev --mode eval --probes $P3 --limit 6 --shard 6 --lean_hs && $PY code/check_lowmem.py phi35 bipia_dev $P3 6
C1=$?
$PY code/extract.py --model qwen3b --set synth_test --mode eval --probes $Q3 --limit 6 --shard 6 --lean_hs && $PY code/check_lowmem.py qwen3b synth_test $Q3 6
C2=$?
rm -rf results/cache/phi35_bipia_dev_eval_*_limit6 results/cache/qwen3b_synth_test_eval_*_limit6
echo "bitwise check lean_hs: phi35 exit $C1, qwen3b exit $C2"
if [ "$C1" = "0" ] && [ "$C2" = "0" ]; then
  for S in bipia_dev synth_test bipia_test; do
    $PY code/extract.py --model phi35 --set $S --mode eval --probes $P3 --lean_hs --max_minutes 20 || { echo "FAIL phi35 $S"; break; }
  done
fi
echo "GPU_END $(date '+%F %T') job_round2_resume2" >> logs/gpu_account.txt
echo JOBDONE > logs/job_round2_resume2.DONE
