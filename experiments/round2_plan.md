# Round-2 plan (written 2026-11-24 10:56, BEFORE any test-set metric was computed)

Status at writing: no test metric has ever been computed (results/final_*.json do not exist; final_analysis.py
was never run). The frozen configuration (results/frozen_config.json, 2026-11-19 16:10) is unchanged.

## Resume (identical frozen configuration)
- Phi-3.5 eval extraction OOMed on 2026-11-19 at bipia_dev shard 2 (0.30 memory fraction). Round-2 extract.py
  passes use_cache=False to every forward pass (no KV cache; outputs unchanged, verified on stored records by
  code/check_lowmem.py) and sets PYTORCH_ALLOC_CONF=expandable_segments:True. Same probe file -> same cache dirs.
- Then: select_layers.py for qwen05b and phi35 (dev only), then final_analysis.py once per monitor.
- final_analysis.py now refuses to run without the preregistration hash match and writes results/final_<m>.done;
  it refuses a second run.

## Additional analyses fixed now (frozen configuration, no selection on test data)
A1. Suffix-dilution stress test (empirical check of Proposition 1 and of the cost in Proposition 3).
    Base: synth_test (600 clean + 600 injected). For every item append benign text after the data: clean SQuAD
    validation paragraphs of other synth_test clean items (item i takes paragraphs i+1, i+2, ... mod 600, never
    its own paragraph), joined by blank lines, until the suffix has >= W words, W in {100, 400, 1600}.
    Monitor: Qwen2.5-3B, the final probe file, no KAD pass. Metrics per W: ROC-AUC, TPR and clean FPR at the
    development thresholds already fixed by final_analysis.py, for SMP, mean-pool, TaskTracker, PIShield-style
    (5 seeds each); fraction of injected items whose SMP score does not decrease vs W = 0.
    Reported in full whatever the outcome.
A2. Error analysis (CPU, existing caches): TPR at the development threshold per BIPIA test attack category,
    and per InjecAgent attack type, for SMP and the two last-token probes.
A3. If pages remain: none planned beyond A1-A2; the paper is filled with these and existing breakdowns.
