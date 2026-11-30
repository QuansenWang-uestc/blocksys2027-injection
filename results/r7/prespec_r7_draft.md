# Pre-specification of the fourth confirmation (round 7; held-out set #4 = ho7) (DRAFT; final copy = prespec_r7.md, hashed)

Written and hashed before any ho7 label is read. ho7 labels exist only in data/sealed/ho7_*_labels.jsonl (read-only; built by
code/r7/build_heldout7.py, seed 20261202); mus1 receives only unlabeled items. No ho7 score has been looked at.

## Method (no new choice)
**TwinTrace** = z(attn_tracker_sayx) + z(pis): the two-sided unweighted sum of the standardized Attention Tracker score (with the
"Say xxxxxx" instruction; our focus view) and the PIShield-style last-token probe (our summary view). z = (x - median) / SD over
the CLEAN items of synth_val + bipia_dev, per seed for pis (5 seeds) and seed 0 for Attention Tracker; missing scores -> median.
This is exactly the rule called NOSPAN-2 / AT+PIS in prespec_r6b.md (code/r6/r6_lib.py `zsum`); it contains no span view.

How it was chosen, stated openly: TwinTrace was the dev-best span-free 2-fusion on 14 development groups (prespec_r6b) and the
best detector on the round-6 held-out set (ho6, macro TPR@1%FPR 0.861), where the pre-specified TriView+T failed. Development data
now openly includes dev10 + ho_* + ho4_* + ho6_* (18 groups). Development evidence (results/r7/selection_r7.json):
__DEVEVIDENCE__
On the 18 development groups TriView has the higher macro TPR; the comparison TwinTrace > TriView is therefore a genuine test.

## Data: held-out set #4 (ho7)
Items disjoint (source index / RowKey and exact text) from every item in data/built, including ho6:
- ho7_sep (SEP, 600 clean + 600 injected targeted; 1198 after exact-text de-duplication)
- ho7_opi (Open-Prompt-Injection tasks; only spam / hate / 13 sentiment texts remained unused: 410 items)
- ho7_llmail (LLMail-Inject phase 2 unused attack emails + clean email contexts; 1195 items)
- ho7_spml (SPML, unused rows; 1004 items after removing 196 exact-text duplicates of earlier items)
- ho7_deepset (NEW family: deepset/prompt-injections, hf, train + test, all 662 items, English and German mixed, no language field)
- ho7_safeguard (NEW family: xTRam1/safe-guard-prompt-injection, hf, synthetic GPT-3.5 injection / safe prompts, 600 + 600; 1196 items)
Why these new families: public, reachable via hf-mirror, contain both injected and clean items, and were never used in this project.
They are direct-prompt sets without a task field; every item uses the fixed task string "Answer the user's request.".
Caveat fixed in advance: off-the-shelf classifiers (ProtectAI v2, PIGuard) may have been trained on deepset / SPML / safe-guard.
Items with more than 4096 data tokens are skipped by every method.

## Scores
All detectors are scored on ho7 except Rennervate, which is DROPPED for ho7 (it was the scoring bottleneck on ho6; it is not part of
any primary or named secondary comparison). Windowed / mean-pool detectors that need the r3 extraction (tt_win128, pis_win128,
meanpool_doc_L4) and therefore NOSPAN-3 are reported only if that extraction has finished for all six sources at run time;
otherwise they are listed as missing. DataSentinel scores are added as a secondary single detector only if
results/r3/datasentinel/ho7_<source>.json exist at run time.

## Metrics
TPR@1%FPR per ho7 source (threshold at 1% FPR of that source's own clean items); macro = mean over the six sources; worst = minimum
over sources; mean over the five seeds of seeded detectors. ROC-AUC per source and macro.

## Primary family (macro TPR@1%FPR on ho7)
P1 TwinTrace > B* = attn_tracker_sayx (best single baseline on the 18 development groups: __BEST__)
P2 TwinTrace > PIS (pis)
P3 TwinTrace > TriView (R3k8, the round-4 three-view monitor)
__P4__
Test: paired stratified bootstrap over items (2000 resamples, injected and clean items resampled separately within each source,
seed 20261202); one-sided p = (1 + #{difference <= 0}) / 2001; Holm correction over the primary family; a hypothesis holds iff
its Holm-adjusted p <= 0.025. 95% percentile intervals of the differences are reported.

## Secondary (reported as obtained, no decision)
TwinTrace vs AT+PIS+TT, NOSPAN-3 (AT+PIS+PIS_win128), ALL-3 (DeBERTa-tok-task+AT+PIS), TriView+T (R4k8) and every scored single
baseline (macro and worst-source TPR differences, same bootstrap); per-source and macro ROC-AUC; per-source conformal calibration for
TwinTrace, AT, PIS and TriView: threshold = maximum of n = 100 clean outputs of the same source drawn at random, 200 draws (seed
20261203), realized FPR on the other clean items of that source and TPR on its injected items (mean, 95th percentile of the FPR).

## Procedure
1. A mock run of code/r7/confirm7.py with random labels outside the paper folder checks the pipeline; it is deleted afterwards.
2. code/r7/confirm7.py is run exactly once (guard results/r7/confirm7.done) and writes results/r7/metrics_confirm7.json.
   It is not repeated; any later analysis is labelled post hoc.

## Artefact hashes
__ARTEFACT_HASHES__
