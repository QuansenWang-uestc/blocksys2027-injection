#!/bin/bash
# Round 4: speed up the last TriView attack jobs by running their not-yet-started user tasks in extra processes
# (same vLLM / score servers / logdir). AgentDojo skips (user task, injection task) pairs whose log already exists
# (force_rerun=False), so the original jobs skip these pairs when they reach them. usage: shard_rest.sh "ut:tag ut:tag ..."
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5
R=$B5/results/r3/e2e/full/triview__important_instructions
for x in $1; do
  ut=${x%%:*}; tag=${x##*:}; name=triview__important_instructions__workspace__$tag
  $PY code/r3/e2e/run_e2e.py --suite workspace --defense triview --attack important_instructions --user_tasks $ut \
    --benchmark_version v1.2 --logdir $R/agentdojo_logs --out $R/jobs/$name.json --tool_log $R/jobs/$name.toollog.jsonl \
    --adojo_path $B5/pydeps_adojo --llm_port 18741 --score_port 18732,18734 > $R/jobs/$name.stdout 2>&1 &
done
wait; echo "$(date '+%F %T') SHARD_REST_DONE"
