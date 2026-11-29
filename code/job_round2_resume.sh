#!/usr/bin/env bash
# Round 2 resume (one lock hold, < 30 min): exact round-1 forward path + expandable_segments allocator (no kernel change).
# (1) bitwise check on 6 stored items with the allocator setting; (2) Phi-3.5 bipia_dev/synth_test/bipia_test;
# (3) analysis A1: Qwen2.5-3B on the suffix stress sets (no KAD).
cd /home/zyc/auto/research/2026-11-19_blocksys27_injection
export HF_HOME=/home/zyc/workspace/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TORCH_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
echo "GPU_START $(date '+%F %T') job_round2_resume" >> logs/gpu_account.txt
P3=results/probes/phi35_smp_final.pt; Q3=results/probes/qwen3b_smp_final.pt
$PY code/extract.py --model phi35 --set bipia_dev --mode eval --probes $P3 --limit 6 --shard 6 && $PY code/check_lowmem.py phi35 bipia_dev $P3 6
C1=$?; rm -rf results/cache/phi35_bipia_dev_eval_*_limit6
echo "bitwise check with expandable_segments: exit $C1"
if [ "$C1" = "0" ]; then
  for S in bipia_dev synth_test bipia_test; do
    $PY code/extract.py --model phi35 --set $S --mode eval --probes $P3 --max_minutes 20 || { echo "FAIL phi35 $S"; break; }
  done
  for W in 100 400 1600; do
    $PY code/extract.py --model qwen3b --set synth_test_suf$W --mode eval --probes $Q3 --no_kad --max_minutes 20 || { echo "FAIL suf$W"; break; }
  done
fi
echo "GPU_END $(date '+%F %T') job_round2_resume" >> logs/gpu_account.txt
echo JOBDONE > logs/job_round2_resume.DONE
