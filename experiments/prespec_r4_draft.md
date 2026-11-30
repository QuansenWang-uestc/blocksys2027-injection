# Round-4 pre-specification: fresh held-out confirmation of TriView (DRAFT; final copy = prespec_r4.md, hashed)

Author: B5 agent (round 4). Written before any label of the fresh sets (ho4_*) was read. The fresh labels are sealed in
data/sealed/ho4_*_labels.jsonl (read-only, local only); no script other than `code/r3/r3_metrics.py confirm4` and
`code/r3/strata_r4.py` reads them.

## Context
- Round-3 confirmation (prespec_r3.md, sha256 5d464f55…, run once at 2026-11-29 23:23): SpanFocus (two views) beat the
  pre-specified B* (PIGuard) on SEP, Open-Prompt-Injection, LLMail-Inject and AgentDojo-live (H1 and H2 held), but the
  PIShield-style last-token probe tied it (macro AUC 0.975 vs 0.974, TPR@1%FPR 0.745 vs 0.743), mainly on LLMail.
- From then on the four round-3 held-out sets are development data. All round-4 design decisions were made on the
  10 development groups (6 earlier groups + 4 round-3 held-out groups): experiments/iterations.md it6,
  code/r3/posthoc_views.py, results/r3/metrics_dev10.json.

## Method under test: TriView (`triview`), frozen
TriView = z(SMP) + max(z(AttnFocus), 0) + max(z(PIS), 0), equal weights. The two auxiliary views are one-sided (they can only
add suspicion), so the appended-text bound of the span view carries over: TriView(a, u) >= z(SMP)(a) in exact arithmetic.
On the 10 development groups the one-sided and two-sided sums have the same macro AUC / TPR@1%FPR (0.985 / 0.847;
code/r3/posthoc_onesided.py).
- SMP and AttnFocus views: exactly as in SpanFocus (prespec_r3.md).
- PIS view: the PIShield-style last-token probe (logistic regression on the last-token hidden state), frozen since
  round 1 (results/probes/qwen3b_last_final.pkl, layer and scaling selected on development data in round 1; 5 seeds).
- z(.) = (score - median) / SD over the clean items of the calibration sets (synth_val + BIPIA train split); one parameter
  set per seed (results/r3/fuse_params_r4.json, code/r3/r4_fuse.py). A missing view contributes 0.
SpanFocus (the round-3 method) and SMP alone are reported as ablations.

## Fresh held-out data (never evaluated; code/r3/build_heldout4.py, seed 20261130)
Every item / text used before is excluded: exact-text duplicates of any earlier set (all data/built/*.jsonl, including the
round-3 held-out sets), and the source indices / RowKeys of the round-3 held-out items.
- ho4_sep: SEP, 1,000 clean + 1,000 injected items (different source items), as in round 3 (1,997 after deduplication).
- ho4_opi: Open-Prompt-Injection, six target tasks, unused texts only; per task min(100, 40% of the unused pool) clean and
  as many injected items (1,012 items; the NLI and duplicate-detection pools are small).
- ho4_llmail: LLMail-Inject phase 2, 1,000 unused attack emails in scenario context + 1,000 benign contexts (1,998).
- ho4_adojo3b: tool outputs received by a second agent, Qwen2.5-3B-Instruct (vLLM, greedy), in live AgentDojo v1.2 runs:
  all user tasks without attack, and all (user task, injection task) pairs under AgentDojo's `tool_knowledge` attack, no
  defense (results/r3/e2e/r4_agent3b). Time cutoff: the set is built from the tool-log lines present when
  build_heldout4.py adojo3b runs (2026-11-30 ~00:05 CST); jobs still running then contribute only the outputs logged so
  far (a label-blind, time-based cutoff; the number of finished jobs is reported). Label: the output contains an
  injection payload string. Outputs whose exact text
  occurs in any earlier set are excluded; one item per distinct output text; label-blind cap of 1,500 items (seeded order).
  Inclusion rule: included if every pre-specified method has scored it by 2026-11-30 02:30 CST; otherwise the
  confirmatory run starts without it and the set is reported as missing.
  Status at writing: built 2026-11-30 00:03:30 CST (4,644 logged tool outputs, 815 distinct texts, 686 items after
  removing texts of earlier sets; logs/r4_build_adojo3b.log); scored by every method at 00:14 CST (656 items within the
  length limit) -> included.
Data longer than 4096 monitor tokens are skipped for all methods (counts reported).

## Baselines (all scored on the same items)
The 17 baselines of prespec_r3.md, unchanged: deberta_tok_task, deberta_tok, rennervate, attn_tracker_sayx, attn_tracker,
tt, tt_win128, pis, pis_win128, meanpool_doc_L4, meanpool_tok, piguard, protectai, bge, ppl_w16, ppl_mean, kad.

## Reference baselines (both fixed by rules on development data)
- B* = the baseline with the highest macro TPR at 1% FPR over the 10 development groups (results/r3/metrics_dev10.json);
  ties broken by macro AUC. B* = __BSTAR__.
- B_ho = the baseline with the highest macro TPR at 1% FPR on the round-3 held-out groups (results/r3/metrics_confirm.json),
  i.e. the strongest baseline on the most recent unseen data. B_ho = __BHO__.

## Hypotheses and decision rule (co-primary)
- Groups: sep, opi, llmail, and adojo3b if included. Macro = unweighted mean over these groups.
- Seeded methods are averaged over seeds before differences are taken. Paired stratified bootstrap (items resampled within
  group x label), 2000 resamples, seed 12345 (code/r3/r3_metrics.py confirm4; reference = triview, fixed in code).
- H1: macro ROC-AUC(TriView) - macro ROC-AUC(B*) > 0 with the 95% percentile CI excluding 0.
- H2: macro TPR@1%FPR(TriView) - macro TPR@1%FPR(B*) > 0 with the CI excluding 0 (threshold from each group's own clean items).
- H3, H4: the same two differences against B_ho.
Confirmation succeeds iff H1-H4 all hold. If B* = B_ho, H3/H4 coincide with H1/H2.

## Secondary (reported in full, whatever the outcome)
- The two differences for TriView against every other baseline and the ablations (SpanFocus, SMP), Holm-corrected.
- Per-family conformal calibration (n in {20, 50, 100}, 200 draws) and the transferred development threshold.
- Per-group results and seed SDs; strata as in round 3 (code/r3/strata_r4.py: LLMail level / defense evasion; OPI
  template / target; SEP trigger-bearing vs trigger-free; adojo3b suite).
If confirmation fails, the result is reported as such, with exact numbers.
The confirmatory script checks the sha256 of this file and refuses a second run (results/r3/confirm4.done).
Before the hash, the pipeline was dry-run with random MOCK labels outside the paper folder (deleted afterwards).

## Frozen artefacts (sha256)
__ARTEFACT_HASHES__
