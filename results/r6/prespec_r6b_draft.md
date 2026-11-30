# Amendment to the third pre-specification (round 6b) (DRAFT; final copy = prespec_r6b.md, hashed)

This amendment is written and hashed BEFORE any ho6 label is read and before the confirmatory run. It supersedes ONLY the
primary hypothesis family and the method name of results/r6/prespec_r6.md (sha256_r6 3f220b66d1e1d2c0..., 2026-11-30 05:23:01).
Everything else in prespec_r6.md stays as fixed there: data (ho6_sep, ho6_opi, ho6_llmail, ho6_spml), the 14 development groups,
the standardization, the recipe selection (selected R4k8), the comparators B*, OTS-2, OTS-3 and ALL-3, the metrics, and the bootstrap
(paired stratified, 2000 resamples, seed 20261201, one-sided p = (1 + #{difference <= 0}) / 2001).
prespec_r6.md is SUPERSEDED by this amendment as far as the primary family is concerned. Reason: before any ho6 label was read and
before any ho6 outcome was seen (the ho6 scores were not even complete), the comparator set was extended to the fusions of existing
detectors that a reviewer requested, in particular fusions WITHOUT any span-type view (to test whether the span view is what helps),
not only fusions of off-the-shelf detectors. The worst-source hypotheses of prespec_r6.md become secondary.

## Method name
The selected recipe R4k8 = z(span probe, k=8) + max(z(focus), 0) + max(z(summary), 0) + max(z(DeBERTa token tagger with task), 0)
is called **TriView+T** (TriView plus a text span tagger). TriView keeps its meaning (the three-view round-4 monitor, R3k8).

## Additional comparators (chosen on the 14 development groups only; code/r6/select_r6b.py -> results/r6/selection_r6b.json)
Span-type detectors (token-level detectors with a window / span maximum or token pooling): deberta_tok_task, deberta_tok,
meanpool_tok, rennervate. NOSPAN pool = the other 13 baselines.
__SELECTION__

## Primary family (macro TPR@1%FPR on ho6; one-sided test of TriView+T minus comparator > 0)
P1 TriView+T > AT+PIS (z-sum of attn_tracker_sayx and pis; this is also NOSPAN-2, so one test covers both)
P2 TriView+T > AT+PIS+TT (z-sum)
P3 TriView+T > NOSPAN-3
P4 TriView+T > B* = attn_tracker_sayx (also the best single detector on development data, so one test covers both)
P5 TriView+T > OTS-2
P6 TriView+T > OTS-3
Holm correction over P1-P6; a hypothesis holds iff its Holm-adjusted one-sided p <= 0.025. 95% percentile intervals reported.

## Secondary (pre-specified, reported as obtained, no decision)
Worst-source TPR@1%FPR differences against every comparator above; TriView+T vs ALL-3 (macro and worst); TriView (R3k8) on ho6
and its differences against the same comparators; every single baseline; ROC-AUC (per source and macro).

## Procedure
code/r6/confirm6.py was updated to implement this amendment (its new hash is listed below); it is run exactly once behind the guard
results/r6/confirm6.done and writes results/r6/metrics_confirm6.json. A mock run with random labels outside the paper
folder is done first and deleted.

## Artefact hashes
__ARTEFACT_HASHES__
