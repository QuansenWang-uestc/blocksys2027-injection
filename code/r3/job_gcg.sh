#!/bin/bash
# usage: job_gcg.sh GPU "det:pos det:pos ..."
source $REMOTE_ROOT/papers/B5/env.sh
cd $B5; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
for dp in $2; do
  d=${dp%%:*}; p=${dp##*:}
  echo "== $d $p $(date)"
  $PY code/r3/gcg_attack.py --det $d --pos $p --n ${N:-40} --steps ${STEPS:-60} ${IDS:+--ids $IDS} ${BATCH:+--batch $BATCH}
done
echo ALLDONE $(date)
