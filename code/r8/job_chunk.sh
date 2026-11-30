#!/bin/sh
# Round 8 chunked TwinTrace scoring, local GPU via the shared lock, one lock hold per (set, W) so other jobs can interleave.
cd ./code/r8
export HF_HOME=$LOCAL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
GP=$LOCAL_PATH
for W in 512 256; do
for S in synth_test_suf100 synth_test_suf400 synth_test_suf1600 synth_test agentdojo bipia_test ho4_adojo3b ho_adojo_live ho6_spml ho_opi ho_llmail ho4_llmail ho6_llmail ho7_deepset ho7_opi ho7_spml ho7_safeguard ho7_llmail; do
  nice -n 10 $LOCAL_PATH $GP chunk_score.py --sets $S --W $W 2>&1 | grep -v -i warn
done; done
echo JOB_CHUNK_DONE $(date)
