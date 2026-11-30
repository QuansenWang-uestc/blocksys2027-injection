# Pre-specification of the third confirmation (round 6; held-out set #3 = ho6) (DRAFT; final copy = prespec_r6.md, hashed)

Written before any ho6 label is read. The ho6 labels exist only in data/sealed/ho6_*_labels.jsonl (read-only, built by
code/r6/build_heldout6.py, seed 20261201); mus1 receives only the unlabeled items. No ho6 score has been looked at.

## Why a third confirmation
After the round-4 confirmation (prespec_r4.md, sha256_r4 55d8040c...), a post-hoc analysis (code/r3/posthoc_r6.py) found that a
fusion of existing detectors chosen on development data (our DeBERTa token tagger + Attention Tracker + PIShield-style probe)
was better than TriView on the round-4 held-out sources. The question for this confirmation is whether the calibrated one-sided
multi-view fusion recipe, frozen on development data that now openly INCLUDES both earlier held-out sets, beats the strongest
single baseline and the best fusions of off-the-shelf detectors on fresh data.

## Data
- Development data (all choices below): the ten development groups of round 4 (synth_test; BIPIA email/table/code; AgentDojo;
  InjecAgent; ho_sep, ho_opi, ho_llmail, ho_adojo_live) PLUS the four round-4 held-out sources (ho4_sep, ho4_opi, ho4_llmail,
  ho4_adojo3b) = 14 groups. Using the round-4 held-out sources as development data is stated openly in the paper.
- Held-out set #3 (ho6), four sources, items disjoint (source index / RowKey and exact text) from every item in data/built:
  ho6_sep (SEP, 800 clean + 800 injected), ho6_opi (Open-Prompt-Injection tasks with unused texts, 794 items),
  ho6_llmail (LLMail-Inject phase 2, unused attack emails + clean email contexts, 1591 items), and the NEW source ho6_spml
  (SPML Chatbot Prompt Injection, Sharma et al. 2024: chatbot system prompt as task, user prompt as data, dataset label;
  1589 items). Items with more than 4096 data tokens are skipped by every method (same rule as before).
  Caveat fixed in advance: SPML is a public data set that off-the-shelf classifiers may have been trained on.

## Standardization and fusion (no ho6 data used)
Every view / detector score x is standardized as z = (x - median) / SD with the median and SD of its scores on the CLEAN items of
the calibration sets synth_val + bipia_dev, per seed for seeded detectors (seed 0 for unseeded ones); missing scores -> median.
Recipe ("multi-view fusion"): z(span) + sum over auxiliary views of max(z(view), 0).
Baseline fusions: unweighted sum of z (the rule of code/r3/posthoc_r6.py).
Scores of trained detectors are evaluated for each of the five seeds; per-source metrics are the mean over seeds.

## Recipe selection (on the 14 development groups only)
Candidates (span window k of the span probe x auxiliary set):
- R3k8  = TriView (span k=8 + focus + summary) [the round-4 pre-specified monitor]
- R4k8  = TriView + max(z(DeBERTa token tagger with task), 0)
- R3k16 = TriView with the span probe at k=16
- R4k16 = R3k16 + max(z(DeBERTa token tagger with task), 0)
Rule: highest development macro TPR@1%FPR over the 14 groups; tie-break (difference < 0.001): higher worst-group TPR@1%FPR.
Selected recipe: __RECIPE__

## Comparators (each chosen on the same 14 development groups by macro TPR@1%FPR, ties by macro AUC)
- (i) B*: the strongest single baseline among the 17 baselines of the paper. __BSTAR__
- (ii) OTS-2 and OTS-3: the best 2- and 3-detector z-sum fusions of the off-the-shelf / training-free detectors
  {attn_tracker_sayx, attn_tracker, piguard, protectai, ppl_w16, ppl_mean, kad}. __OTS2__ __OTS3__
- (iii) ALL-3: the best 3-detector z-sum fusion over all 17 baselines (includes detectors we trained, e.g. the DeBERTa tagger). __ALL3__

## Metrics
TPR@1%FPR per ho6 source with the threshold at 1% FPR of that source's own clean items (as in round 4); macro = mean over the
four sources; worst = minimum over the four sources of the per-source TPR@1%FPR. Secondary: per-source and macro ROC-AUC.

## Hypotheses (primary family, 6 tests)
H1 recipe > B* (macro TPR), H2 recipe > B* (worst TPR), H3 recipe > OTS-2 (macro), H4 recipe > OTS-2 (worst),
H5 recipe > OTS-3 (macro), H6 recipe > OTS-3 (worst).
Test: paired stratified bootstrap over items (2000 resamples, resampling injected and clean items separately within each source,
seed 20261201); one-sided p = (1 + #{difference <= 0}) / 2001; Holm correction over the six tests; a hypothesis holds iff its
Holm-adjusted p <= 0.025. 95% percentile intervals of the differences are reported.
Secondary (reported as obtained, no decision): recipe vs ALL-3 (macro and worst, same bootstrap); recipe vs every single baseline;
ROC-AUC; the round-4 TriView (R3k8) on ho6.

## Procedure
1. code/r6/select_r6.py computes the selection and comparators on development data only (results/r6/selection_r6.json).
2. code/r6/finalize_prespec_r6.py fills the placeholders, adds artefact hashes, writes results/r6/prespec_r6.md (read-only) and
   appends its sha256 with a timestamp to logs/prereg_hash.txt.
3. A mock run of code/r6/confirm6.py with random labels outside the paper folder checks the pipeline; it is deleted afterwards.
4. code/r6/confirm6.py is run exactly once (guard results/r6/confirm6.done) and writes results/r6/metrics_confirm6.json.
   If a problem appears afterwards, the run is not repeated; any later analysis is labelled post hoc.

## Artefact hashes
__ARTEFACT_HASHES__
