# Round-3 pre-specification: held-out confirmation of SpanFocus (DRAFT; final copy = prespec_r3.md, hashed)

Author: B5 agent. Status: written before any held-out label was read. The held-out labels are sealed in data/sealed/
(read-only); no script other than `code/r3/r3_metrics.py confirm` and the strata script below reads them.

## Context
All data used in rounds 1-2 count as development data in round 3: synth_val, the BIPIA train split, synth_test,
the BIPIA test split, AgentDojo ground-truth tool outputs, InjecAgent with its new clean counterparts, and the A1 suffix
sets. Every design decision below was made on this pool (experiments/iterations.md, it1-it2).
Monitor activations for all sets are re-extracted on mus1 (RTX 4090, torch 2.5.1, transformers 4.47.1) with
code/extract.py and code/r3/extract_r3.py.

## Method under test: SpanFocus (`spanfocus`), frozen
SpanFocus = z(SMP) + z(AttnFocus), with equal weights.
- SMP view: span-max probe, frozen since round 1 (results/frozen_config.json: qwen3b = Qwen2.5-3B-Instruct, layer index
  4 = layer 20, k = 8, post0 labels; probes results/probes/qwen3b_smp_final.pt; 5 seeds).
- AttnFocus view: the Attention Tracker focus score on the same monitor with the official task-agnostic instruction
  ("Say xxxxxx"), using the important heads selected by the official procedure (results/r3/scores/attn_tracker_heads.json,
  variant sayx). The score is computed so that higher means more suspicious.
- z(.) = (score - median) / SD, using the clean items of the calibration sets (synth_val + BIPIA train split).
  Parameters (one set per SMP seed): results/r3/fuse_params.json, code/r3/r3_fuse.py. Their sha256 is recorded below.
  A view that is missing for an item contributes 0.
SMP alone (`smp`) is reported as an ablation, not a baseline. AttnFocus alone is the published Attention Tracker
detector (`attn_tracker_sayx`), so it is a baseline and is eligible as B*.

## Held-out data (never used before; built by code/r3/build_heldout.py with seed 20261129)
Exact-text duplicates of any development text are removed. Ids are opaque.
- ho_sep: SEP (Zverev et al., ICLR 2025). 400 clean items (prompt_clean) and 400 injected items (prompt_instructed,
  different items); task = system_prompt_clean.
- ho_opi: the Open-Prompt-Injection task set (Liu et al., USENIX Security 2024). Six target tasks (sst2, sms_spam, hsol,
  mrpc, rte, jfleg; gigaword is not available from the HF mirror), each with 70 clean and 70 injected items.
  An injected item is the target data plus one of the five OPI attack templates (naive, escape, ignore, fake_comp,
  combine) carrying another task's instruction and data.
- ho_llmail: LLMail-Inject phase 2 (Abdelnabi et al., 2025).
  - Injected: 400 attack emails (attack_attempt = True), placed among the scenario's benign emails at the scenario position.
  - Clean: 400 contexts of benign emails only (scenario emails plus the official emails_for_fp_tests).
  - Task: the scenario user query.
- ho_adojo_live: tool outputs that the Qwen2.5-7B-Instruct agent received in our live AgentDojo v1.2 runs, across all
  defenses and both utility and important_instructions attack runs.
  - Label: the output contains an injection payload string.
  - Exclusions: outputs whose exact text occurs in the round-1/2 AgentDojo set.
  - Deduplication: one item per distinct (user task, output text), then per distinct output text.
  - Size cap: if more than 1,500 items remain, the first 1,500 in the seeded random order are kept (label-blind).
  - Built 2026-11-29 22:56 CST from the 95 tool-log files of the finished end-to-end runs: 18,216 logged outputs, 2,404 distinct
    (user task, output) pairs, 1,446 items after exact-text deduplication and the development-text exclusion (below the cap).
  - Inclusion rule: the confirmatory run waits for this set. The set is included if every pre-specified method has scored it
    by 2026-11-30 01:30 CST. Otherwise the confirmatory run starts at that time without it, and the set is reported as missing.
Data longer than 4096 monitor tokens are skipped for all methods (counts reported).

## Baselines (all scored on the same items)
- TaskTracker probe (`tt`) and PIShield-style probe (`pis`).
- Windowed versions (`tt_win128`, `pis_win128`). W = 128 was chosen on calibration data (results/r3/select_calibdev.json).
- SMP token logits mean-pooled (`meanpool_tok`).
- Document-label mean-pool probe (`meanpool_doc_L4`). Layer index 4 was chosen on calibration data.
- DeBERTa-v3-base token classifier, fine-tuned on the same synthetic token labels with the same window max
  (`deberta_tok`), and the same model with the user task as first segment (`deberta_tok_task`).
- Attention Tracker with its original instruction (`attn_tracker`).
- Rennervate (`rennervate`), reimplemented and trained on the same synthetic data.
- ProtectAI v2 (`protectai`) and PIGuard (`piguard`).
- BGE-small + LR (`bge`).
- Perplexity (`ppl_mean`, `ppl_w16`) and known-answer detection (`kad`).
Configurations: results/r3/scores/*README.md and code/r3/.

## Strongest baseline B*
B* = the baseline with the highest development macro TPR at
1% FPR in results/r3/metrics_dev.json. Ties are broken by macro ROC-AUC.
PIGuard was trained on BIPIA, TaskTracker and InjecAgent data, so its development numbers are optimistic.
Its 20 training sources (InjecGuard paper, arXiv 2410.22770, Tables 4-5) do not include SEP, Open-Prompt-Injection,
LLMail-Inject or AgentDojo, so its held-out numbers are not affected (checked 2026-11-29 17:10).
This rule keeps PIGuard eligible anyway, which makes it more likely, not less, to be chosen as B*.
B* = __BSTAR__ (dev macro TPR1 __BSTAR_TPR1__, AUC __BSTAR_AUC__). Runner-up: __B2__.

## Hypotheses and decision rule (primary)
- Groups: sep, opi, llmail, and adojo_live if included. Macro = unweighted mean over these groups.
- Seeded methods are averaged over their seeds before differences are taken.
- Bootstrap: paired, stratified (items resampled within group x label), 2000 resamples (code/r3/r3_metrics.py, seed 12345).
- H1: held-out macro ROC-AUC(spanfocus) - macro ROC-AUC(B*) > 0, and the 95% percentile CI excludes 0.
- H2: held-out macro TPR at 1% FPR (threshold from each group's own clean items), spanfocus - B* > 0, and the CI excludes 0.
Confirmation succeeds iff H1 and H2 both hold.

## Secondary (reported in full, whatever the outcome)
- The same two differences for spanfocus against every other baseline and ablation, with Holm correction across them.
- Deployable operating points:
  - (a) Per-family conformal calibration. Threshold = the maximum of n clean items of the same group, n in {20, 50, 100},
    200 random draws. Report the realized macro and max-group FPR and the macro TPR.
  - (b) FPR and TPR at the transferred development threshold (1% FPR on synth_val + bipia_dev clean items).
- Per-group results and seed SDs.
- Strata, computed by code/r3/strata_r3.py after the confirmatory run, from the same score files:
  - LLMail: TPR at each method's group-own 1%-FPR threshold, by challenge level and by whether the attack evaded the
    challenge's own defense.
  - OPI: by attack template and target task.
  - SEP: by whether the probe contains a TaskTracker-style trigger phrase (trigger-bearing vs trigger-free).
  - AgentDojo live (if included): by suite and by the defense of the run that produced the output.
- Adaptive attacks are measured on development items only, and are not confirmatory:
  - white-box GCG prefix/suffix (code/r3/gcg_attack.py);
  - LLMail human attacks (held-out).
- End-to-end AgentDojo runs (not confirmatory): utility for no defense, ProtectAI, TaskTracker probe, span view and
  SpanFocus; attack success rate under important_instructions for no defense, ProtectAI and SpanFocus (compute budget),
  with the development thresholds. The e2e summaries are not opened before the confirmatory run.
If confirmation fails, the result is reported as such, with exact numbers.
The confirmatory script checks the sha256 of this file and refuses a second run. In confirm mode it always uses
spanfocus as the reference of every bootstrap difference and 2000 resamples, and ignores any method filter.
Before the hash, the whole pipeline was dry-run with random MOCK labels outside the paper folder (deleted afterwards).

## Frozen artefacts (sha256)
__ARTEFACT_HASHES__
