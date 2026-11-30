#!/bin/bash
# usage: job_mus1_extract.sh GPU MODE   (MODE=base: extract.py eval with frozen probes; MODE=r3: extract_r3.py)
source $REMOTE_ROOT/papers/B5/env.sh
cd $B5; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 B5_CACHE=results/r3/cache_base B5_MEMFRAC=0.6
SETS=${SETS:-"synth_val bipia_dev synth_test bipia_test agentdojo injecagent_test ho_sep ho_opi ho_llmail"}
for s in $SETS; do
  echo "== $s $(date)"
  if [ "$2" = base ]; then
    $PY code/extract.py --model qwen3b --set $s --mode eval --probes results/probes/qwen3b_smp_final.pt --max_minutes 600
  else
    $PY code/r3/extract_r3.py --set $s
  fi
done
echo ALLDONE $(date)
