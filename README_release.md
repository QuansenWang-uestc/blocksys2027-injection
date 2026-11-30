# TwinTrace: calibrated fusion of attention and hidden-state signals for detecting prompt injection in untrusted LLM inputs — code, data and results

Supplementary release for the BlockSys 2027 paper. It contains the supplementary PDF, all code, the four
pre-specifications with their hashes, the built evaluation data, the labels of the confirmation sets (released after
the single confirmatory runs), every per-item detector score, and the result files from which every number in the paper
is generated.

## Contents
- `BlockSys2027_injection_supplement.pdf`: supplementary material.
- Pre-specifications (SHA-256 hashes and recording times in `logs/prereg_hash.txt`; a `*.done` file marks each single run):
  `experiments/prespec_r3.md` (first confirmation, SpanFocus), `experiments/prespec_r4.md` (second, TriView),
  `results/r6/prespec_r6.md` + `prespec_r6b.md` (third, TriView+T, with the span-free sum as a comparator),
  `results/r7/prespec_r7.md` + `prespec_r7b.md` (final confirmation of TwinTrace on six fresh sources; r7b only fixes the
  file format of the DataSentinel loader). `experiments/iterations.md` is the development log.
- `data/built/*.jsonl`: all development and confirmation items (confirmation items without labels), except
  `ho_llmail.jsonl` and `ho7_llmail.jsonl`, which `code/r3/build_heldout.py` and `code/r7/build_heldout7.py` rebuild from the
  public LLMail-Inject data (e-mails in them contain a placeholder credential string that trips secret scanners),
  `ho4_llmail.jsonl` (size limit; rebuilt by `code/r3/build_heldout4.py` with its fixed seed), and the
  appended-text sets `synth_test_suf{100,400,1600}.jsonl`, which `code/build_suffix_sets.py` rebuilds deterministically from
  `synth_test.jsonl`; `data/sealed/*_labels.jsonl`: labels of the confirmation sets.
- Per-item scores of every detector and seed: `results/r3/allscores_json/` (development and first two confirmations),
  `results/r6/allscores_json/`, `results/r7/allscores_json/`; DataSentinel scores in `results/r3/datasentinel/`.
- Metrics: `results/r7/metrics_confirm7.json` (final confirmation: primary hypotheses, all baselines, worst source,
  calibration draws), `results/r7/posthoc_source_r7.json` and `results/r7/posthoc_rennervate_r7.json` (post-hoc analyses after the
  single run: source-level robustness; Rennervate scored on the fresh sources, per-item scores in `results/r7/scores/rennervate/`),
  `results/r6/metrics_confirm6.json` (third confirmation), `results/r3/metrics_confirm4.json`,
  `metrics_confirm.json`, `metrics_dev10.json`; `results/r3/dev_twintrace.json` (TwinTrace and all fusions on the eighteen
  development groups, appended-text dilution); `posthoc_r5.json`, `posthoc_r6.json`, `strata_*.json`,
  `fusion_variants_*.json`, `fuse_params*.json` (clean-calibration statistics). `e2e/` holds an exploration of the earlier
  span-based monitor that the paper does not report (GCG explorations are not shipped; they are summarized in `experiments/iterations.md`).
- Round 8 post-hoc deployment analyses (Section 5.2 of the paper; no new confirmation): `code/r8/` and `results/r8/`
  (`posthoc_r8.json`: agent development groups, fusion with PIGuard/ProtectAI under the same clean-only rule, seed variability,
  calibration exceedance, other operating points, offset analysis; `fusion_r8.json`; `dilution_r8.json`: appended benign text with
  per-source and length-matched thresholds; `chunk/*.json.gz` and `chunk_score.py`: chunked TwinTrace scores of the appended-text sets;
  `latency_r8.json`).
- `code/r7/`: the final confirmation (set builder, selection, TwinTrace and baseline scoring, `confirm7.py`, which checks the
  hash and refuses a second run); `code/r6/`: the third confirmation; `code/r3/`: the shared pipeline (below);
  `code/`: data builders, activation extraction and probe training.
- `review/r3/recompute_r3.py`: independent recomputation of the paper's numbers from the per-item scores and labels
  (`review/r3/recompute_report.txt`: last run, 0 failures), including the metrics of the final confirmation.
- `manuscript/`, `supplementary/`, `figures_src/`, `build.sh`: LaTeX sources, figure scripts and the build script.

TwinTrace score: z(PIShield-style probe logit) + z(-Attention Tracker focus score), each standardized with the median and
standard deviation of clean synthetic-validation and BIPIA-train items (per probe seed); threshold per source.

Machine-specific paths in scripts are replaced by `$REMOTE_ROOT` (GPU server) and `$LOCAL_PATH`.
Not included: model weights (including the DataSentinel detector), probe weights, activation caches, raw benchmark
repositories, vendored Python packages.

## Shared pipeline (`code/r3/`)
| Script | What it does |
|---|---|
| `extract_r3.py`, `job_mus1_extract.sh` | monitor forward passes (span view token logits, last-token states) |
| `attn/attn_tracker.py` | focus view (Attention Tracker, "Say xxxxxx" instruction, selected heads) |
| `attn/rn_*.py` | Rennervate reimplementation |
| `text/*.py` | DeBERTa token classifiers, PIGuard, ProtectAI, DataSentinel (`datasentinel_score.py`) |
| `r3_scores.py`, `r3_fuse.py`, `r4_fuse.py`, `refresh_scores.sh` | per-item scores of all detectors; SpanFocus and TriView fusion |
| `build_heldout.py`, `build_heldout4.py` | first and held-out confirmation sets (labels written to `data/sealed`) |
| `finalize_prespec.py`, `finalize_prespec_r4.py` | fill the rule-based reference baselines, hash the pre-specification |
| `r3_metrics.py` (`dev10`, `confirm`, `confirm4`) | metrics, bootstrap, calibration; the confirm modes check the hash and refuse a second run |
| `strata_dev.py`, `strata_r3.py`, `strata_r4.py` | pre-specified strata |
| `dev_twintrace.py` | TwinTrace and fusions on all development groups, appended-text dilution |
| `fusion_variants_r4.py`, `posthoc_*.py` | fusion variants on development data; `posthoc_r5.py`: post-hoc analyses after the confirmation (worst source, fusion variants on held-out data, calibration draws, development-threshold FPR); `posthoc_r6.py`: fusions of existing detectors, one-sided versus two-sided fusion, span-window sensitivity |
| `appended_text.py`, `gcg_attack.py`, `job_gcg.sh` | benign padding and white-box GCG |
| `e2e/*` | AgentDojo end-to-end runs (vLLM agent, detector server, summary) |
| `write_numbers_r3.py` + `numbers_spec_r3.py` | the only writer of `manuscript/numbers.tex` |
| `make_table_templates.py`, `make_strata_table.py`, `export_allscores.py` | tables and score export |

## Data and licences
The items are built from public benchmarks (SQuAD 2.0, BIPIA, InjecAgent, AgentDojo, TaskTracker assets, SEP,
Open-Prompt-Injection, LLMail-Inject, SPML, deepset prompt-injections, SafeGuard prompt-injection); see `data/LICENSES` and the original licences of each benchmark.
