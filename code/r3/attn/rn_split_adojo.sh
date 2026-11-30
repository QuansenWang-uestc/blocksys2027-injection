#!/bin/bash
# B5 main (17:15): split Rennervate scoring of agentdojo over two GPUs. When worker A has finished bipia_dev, stop it
# (it would start agentdojo in full) and score part 0/2 on GPU5; when worker C has finished its queue, score part 1/2
# on GPU4. Each part retries after CUDA OOM and resumes from its partial file. Then merge.
source $REMOTE_ROOT/papers/B5/env.sh; cd $B5; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=results/r3/scores/rennervate
part() {  # part GPU
  for try in 1 2 3 4 5 6 7 8; do
    [ -f $R/agentdojo_part$1of2.s4.json ] && break
    echo "== part $1 try $try $(date)"
    CUDA_VISIBLE_DEVICES=$2 $PY code/r3/attn/rn_score.py --sets agentdojo --part $1 --nparts 2 || sleep 90
  done
}
(
  until [ -f $R/bipia_dev.s4.json ]; do sleep 20; done
  tmux kill-session -t ccp_B5_rnsA; sleep 5
  part 0 5
) > logs/rn_split_p0.log 2>&1 &
(
  until grep -q RNSCORE_DONE logs/rn_score_C.log; do sleep 20; done
  part 1 4
) > logs/rn_split_p1.log 2>&1 &
wait
[ -f $R/agentdojo_part0of2.s4.json ] && [ -f $R/agentdojo_part1of2.s4.json ] && $PY code/r3/attn/rn_merge.py agentdojo 2
echo SPLIT_DONE $(date)
