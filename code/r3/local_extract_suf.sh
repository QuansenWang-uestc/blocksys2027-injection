#!/bin/sh
# Local (RTX 5090, <=10 GiB, <=20 min per GPU-lock hold) base extraction of the appended-text development sets into
# results/r3/cache_base, so that the span view and SpanFocus are scored with the same code path as all other sets.
cd .
export HF_HOME=$LOCAL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 B5_CACHE=results/r3/cache_base B5_MEMFRAC=0.30
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
PY=$LOCAL_PATH
for S in synth_test_suf1600 synth_test_suf400 synth_test_suf100; do
  for i in 1 2 3 4 5 6 7 8; do
    ls -d results/r3/cache_base/qwen3b_${S}_eval_*/DONE >/dev/null 2>&1 && break
    nice -n 10 $LOCAL_PATH $PY code/extract.py --model qwen3b --set $S --mode eval --probes results/probes/qwen3b_smp_final.pt --max_minutes 18
  done
done
echo LOCAL_SUF_DONE $(date)
