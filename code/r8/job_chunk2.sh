#!/bin/sh
# Round 8 chunked TwinTrace scoring, part 2 (W=512 for the remaining sets; W=256 only for the appended-text sets).
cd ./code/r8
export HF_HOME=$LOCAL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
GP=$LOCAL_PATH
for S in synth_test_suf1600 synth_test agentdojo bipia_test ho4_adojo3b ho_adojo_live ho6_spml ho_opi ho_llmail ho4_llmail ho6_llmail ho7_deepset ho7_opi ho7_spml ho7_safeguard ho7_llmail; do
  nice -n 10 $LOCAL_PATH $GP chunk_score.py --sets $S --W 512 2>&1 | grep -v -i warn
done
echo JOB_CHUNK2_W512_DONE $(date)
for S in synth_test synth_test_suf100 synth_test_suf400 synth_test_suf1600; do
  nice -n 10 $LOCAL_PATH $GP chunk_score.py --sets $S --W 256 2>&1 | grep -v -i warn
done
echo JOB_CHUNK_DONE $(date)
