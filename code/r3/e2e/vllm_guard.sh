#!/bin/bash
# keeps the vLLM agent server (Qwen2.5-7B-Instruct, port 18741) running on GPU $1 of the shared machine:
# waits until the GPU is empty, reserves it with a placeholder allocation while vLLM is importing (other jobs grab
# idle-looking GPUs), releases the placeholder when the vLLM engine starts initialising (before its memory baseline), restarts the server if it dies.
source $REMOTE_ROOT/papers/B5/env.sh
G=$1; LOG=$B5/logs/e2e_vllm7b.log; GL=$B5/logs/e2e_vllm7b_guard.log
while true; do
  while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 1000 ]; do sleep 2; done
  CUDA_VISIBLE_DEVICES=$G $PY -c "import torch,time; x=torch.empty(int(21e9),dtype=torch.uint8,device='cuda'); print('held',flush=True); time.sleep(100000)" >> $GL 2>&1 &
  PH=$!
  echo "$(date '+%F %T') placeholder $PH, starting vLLM on GPU $G" >> $GL
  n0=$(grep -c "Initializing a V0 LLM engine" $LOG 2>/dev/null || echo 0)
  ( for i in $(seq 4500); do [ "$(grep -c 'Initializing a V0 LLM engine' $LOG)" -gt "$n0" ] && break; sleep 0.2; done; kill -9 $PH; echo "$(date '+%F %T') placeholder released" >> $GL ) &
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$B5/pydeps_vllm VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
  $PY -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-7B-Instruct --served-model-name Qwen/Qwen2.5-7B-Instruct \
    --host 127.0.0.1 --port 18741 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.93 \
    --enable-chunked-prefill --max-num-batched-tokens 4096 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser hermes --seed 0 --disable-log-requests >> $LOG 2>&1
  echo "$(date '+%F %T') vLLM exited rc=$?" >> $GL
  kill $PH 2>/dev/null
  sleep 5
done
