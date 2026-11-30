#!/usr/bin/env bash
# CPU probe training for the extra monitors, then their GPU eval passes (dev + test), sequentially.
cd .
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
P=$LOCAL_PATH
until [ -f results/probes/qwen3b_train_info_final.json ]; do sleep 15; done
for M in qwen05b phi35; do
  until ls results/cache/${M}_synth_train_train_*/DONE 2>/dev/null | grep -v limit | grep -q DONE; do sleep 15; done
  nice -n 10 $P code/train_probes.py $M final --seeds 0,1,2,3,4 --variants post0:0 --layers 3 --last 1 > logs/train_probes_${M}_final.log 2>&1 || exit 1
  nohup bash -c "nice -n 10 $LOCAL_PATH bash code/job_extract_eval.sh $M results/probes/${M}_smp_final.pt synth_val bipia_dev synth_test bipia_test > logs/extract_final1_${M}.log 2>&1; nice -n 10 $LOCAL_PATH bash code/job_extract_eval.sh $M results/probes/${M}_smp_final.pt agentdojo injecagent_test > logs/extract_final2_${M}.log 2>&1" > /dev/null 2>&1 &
done
wait
