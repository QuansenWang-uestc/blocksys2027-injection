#!/usr/bin/env bash
# Round 2: (1) check that use_cache=False reproduces stored round-1 records (phi35 and qwen3b, 6 items each);
# (2) resume Phi-3.5 eval extraction with the identical frozen configuration (same probe file -> same cache dirs).
cd .
export HF_HOME=$LOCAL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TORCH_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=$LOCAL_PATH
echo "GPU_START $(date '+%F %T') job_round2_phi35" >> logs/gpu_account.txt
P3=results/probes/phi35_smp_final.pt; Q3=results/probes/qwen3b_smp_final.pt
$PY code/extract.py --model phi35 --set bipia_dev --mode eval --probes $P3 --limit 6 --shard 6 && \
$PY code/check_lowmem.py phi35 bipia_dev $P3 6
C1=$?
$PY code/extract.py --model qwen3b --set synth_test --mode eval --probes $Q3 --limit 6 --shard 6 && \
$PY code/check_lowmem.py qwen3b synth_test $Q3 6
C2=$?
echo "lowmem check exit codes: phi35 $C1 qwen3b $C2"
if [ "$C1" = "0" ]; then
  for S in bipia_dev synth_test bipia_test; do
    $PY code/extract.py --model phi35 --set $S --mode eval --probes $P3 --max_minutes 25 || break
  done
fi
echo "GPU_END $(date '+%F %T') job_round2_phi35" >> logs/gpu_account.txt
echo JOBDONE > logs/job_round2_phi35.DONE
