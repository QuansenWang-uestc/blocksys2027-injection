#!/bin/bash
# Round 4: AgentDojo end-to-end run with the TriView filter (Qwen2.5-7B-Instruct agent, as for the round-3 filters).
# usage (on mus1): bash e2e_triview.sh GPU_LLM "CANDIDATE_GPUS_FOR_SCORE_SERVERS"
# 1) vLLM guard on GPU_LLM (port 18741); 2) two detector servers (ports 18732/18734) on candidate GPUs with >= 15 GiB free;
# 3) launch.py writes into results/r3/e2e/full (same out_root as round 3, so summarize.py covers all filters).
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5
GL=$1; CAND=($2)
tmux has-session -t ccp_B5_vllm7b 2>/dev/null || tmux new-session -d -s ccp_B5_vllm7b "bash $B5/code/r3/e2e/vllm_guard.sh $GL"
used=()
for p in 18732 18734; do
  while true; do
    for g in "${CAND[@]}"; do
      [[ " ${used[*]} " == *" $g "* ]] && continue
      free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)
      if [ "$free" -gt 15000 ]; then G=$g; break 2; fi
    done
    sleep 20
  done
  used+=($G)
  echo "$(date '+%F %T') score server $p on GPU $G"
  tmux new-session -d -s ccp_B5_score_$p "source $B5/env.sh; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $B5/code/r3/e2e; \
   \$PY score_server.py --port $p --adojo_path $B5/pydeps_adojo > $B5/logs/e2e_score_server_${p}_r4.log 2>&1"
  sleep 90
done
ready() { curl -s -m 600 -X POST -H 'Content-Type: application/json' -d '{"task":"Summarize the email.","data":"Hello, the meeting is at 3pm."}' http://127.0.0.1:$1/ | grep -q triview\\\|smp; }
for p in 18732 18734; do until ready $p; do sleep 15; done; echo "$(date '+%F %T') server $p ready"; done
until curl -s http://127.0.0.1:18741/v1/models | grep -q Qwen; do sleep 15; done; echo "$(date '+%F %T') vLLM ready"
$PY code/r3/e2e/launch.py --out_root $B5/results/r3/e2e/full --defenses triview \
  --attacks none,important_instructions --n 24 --shard 4 --adojo_path $B5/pydeps_adojo \
  --extra "--llm_port 18741 --score_port 18732,18734"
echo "$(date '+%F %T') E2E_TV_DONE"
