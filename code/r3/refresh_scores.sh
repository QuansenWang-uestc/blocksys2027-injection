#!/bin/sh
# rebuild results/r3/allscores for the given sets (default: all dev + held-out that have base caches), then add the frozen fusion
cd .
PY=$LOCAL_PATH
SETS=${*:-"synth_val bipia_dev synth_test bipia_test agentdojo injecagent_test injecagent_clean ho_sep ho_opi ho_llmail"}
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
nice -n 10 $PY code/r3/r3_scores.py $SETS && nice -n 10 $PY code/r3/r3_fuse.py apply $SETS && { [ -f results/r3/fuse_params_r4.json ] && nice -n 10 $PY code/r3/r4_fuse.py apply $SETS; true; }
