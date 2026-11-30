#!/bin/bash
# usage (on mus1): bash start_servers.sh <gpu_llm|-> <gpu_score|-> [model] [gpu_mem_util]
# starts tmux sessions ccp_B5_vllm (port 18731) and ccp_B5_score2/3 (ports 18732/18733)
source $REMOTE_ROOT/papers/B5/env.sh
GL=$1; GS=$2; MODEL=${3:-Qwen/Qwen2.5-7B-Instruct}; UTIL=${4:-0.92}; MAXLEN=${5:-32768}
if [ "$GL" != "-" ]; then
tmux new-session -d -s ccp_B5_vllm "source $B5/env.sh; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GL PYTHONPATH=$B5/pydeps_vllm VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1; \
 $PY -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name $MODEL \
 --host 127.0.0.1 --port 18731 --dtype bfloat16 --max-model-len $MAXLEN --gpu-memory-utilization $UTIL --enable-prefix-caching \
 --enable-auto-tool-choice --tool-call-parser hermes --seed 0 --disable-log-requests > $B5/logs/e2e_vllm.log 2>&1"
fi
if [ "$GS" != "-" ]; then
for p in 18732 18733; do
tmux new-session -d -s ccp_B5_score_$p "source $B5/env.sh; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GS OMP_NUM_THREADS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $B5/code/r3/e2e; \
 $PY score_server.py --port $p --adojo_path $B5/pydeps_adojo > $B5/logs/e2e_score_server_$p.log 2>&1"
done
fi
