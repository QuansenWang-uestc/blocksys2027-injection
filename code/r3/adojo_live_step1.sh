#!/bin/sh
# ho_adojo_live, step 1 (local): copy the e2e tool logs back, build the set (labels sealed locally only), send the
# unlabeled items to mus1 and start scoring there; run the CPU text baselines locally. usage: adojo_live_step1.sh GPU_A GPU_B
set -e
cd .
B=$REMOTE_ROOT/papers/B5
PY=$LOCAL_PATH
rsync -a --include='*/' --include='*.toollog.jsonl' --include='*.json' --exclude='*' mus1:$B/results/r3/e2e/full/ results/r3/e2e/full/
$PY code/r3/build_heldout.py adojo_live
rsync -a data/built/ho_adojo_live.jsonl mus1:$B/data/built/ho_adojo_live.jsonl
ssh mus1 "tmux new-session -d -s ccp_B5_newset_adl 'bash $B/code/r3/job_newset.sh ho_adojo_live $1 $2 > $B/logs/newset_adl.log 2>&1'"
echo "$(date '+%F %T') ho_adojo_live built locally (labels sealed locally only), items sent to mus1; tmux ccp_B5_newset_adl: job_newset.sh ho_adojo_live $1 $2" >> logs/remote_mus1.log
HF_HOME=$LOCAL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 EXTRA_SETS=ho_adojo_live OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  nohup nice -n 10 $PY code/text_baselines.py > logs/r3_text_baselines_adl.log 2>&1 &
echo STEP1_OK
