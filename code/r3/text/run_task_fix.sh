#!/bin/bash
# B5 main (16:25): seeds 3 and 4 of deberta_tok_task were never trained (CUDA OOM on the shared GPU 3 stopped run_variant.sh,
# set -e). Train them with the selected setting (results/r3/text_logs/select_task.json: lr 2e-5, 3 epochs) and score the dev
# sets, injecagent_clean and the held-out sets, exactly as run_variant.sh / run_ho.sh do. GPU from CUDA_VISIBLE_DEVICES.
source $REMOTE_ROOT/papers/B5/env.sh; export PYTHONPATH=$B5/pydeps_text:$PYTHONPATH
cd $B5/code/r3/text
for S in 3 4; do
  [ -d $B5/ckpt/r3_text/task_s$S ] || $PY deberta_tok.py train --variant task --seed $S --lr 2e-05 --epochs 3
  $PY deberta_tok.py score --variant task --seed $S
  $PY deberta_tok.py score --variant task --seed $S --sets injecagent_clean ho_sep ho_opi ho_llmail
done
echo TASKFIX_DONE $(date)
