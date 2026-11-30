# Amendment to the third pre-specification (round 6b) (final, written 2026-11-30 05:28 CST)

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
- NOSPAN-2 = `attn_tracker_sayx+pis` (dev macro TPR1 0.779, worst group 0.381, macro AUC 0.972).
- NOSPAN-3 = `attn_tracker_sayx+pis+pis_win128` (dev macro TPR1 0.747, worst group 0.357, macro AUC 0.963).
- AT+PIS: dev macro TPR1 0.779, worst group 0.381, macro AUC 0.972; AT+PIS+TT: dev macro TPR1 0.734, worst group 0.215, macro AUC 0.973.
- Best single detector on development data: `attn_tracker_sayx` (= B*).
- For reference, TriView+T (R4k8): dev macro TPR1 0.890, worst group 0.542, macro AUC 0.989.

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
- results/r6/prespec_r6.md: 3f220b66d1e1d2c0d9d7889c0b99aae16df45013a0f309bdbd0235916d1ef75b
- results/r6/selection_r6.json: 644382e5065f799495d43b5c960090511c77d54eadce95a6e08b33a0fc0b2483
- results/r6/selection_r6b.json: b510624c634b0e4110818ae240d1aea18a77943590e1f53b618a338e4bdd72a9
- code/r6/build_heldout6.py: 12a68e06bcedac88e4b834e46096bfb08ca80a903c2fef44abde50308ad3ce1f
- code/r6/confirm6.py: 9526dff216fc1c8105c6ef804deae665dcb06b8a938300061e5a0243c1504338
- code/r6/fetch_r6.sh: c69abab6dd95e22a0195b3579fea26a6ff2f34d4877a044a6d32b6ddca4d2106
- code/r6/finalize_prespec_r6.py: ae913a9c41abbe1c0c54d42fbada02ecb6c97aad4f800174f1f6f4d73bf7bfe1
- code/r6/finalize_prespec_r6b.py: 9a5dc02f4c7582ab359a14503f07dc28e5fafe58b4905beb1449db21f7bbbc92
- code/r6/job_newset6.sh: 0564d9b23557bbd375c6b2ecf6f3f76c2f16661ecaf592eec7211db42bff6103
- code/r6/r6_lib.py: 0bb13bc87ff2672529bd81072f1484df6316bd601fb632f7d7131c7ac27656ba
- code/r6/r6_scores.py: 0e0f687f182f7fb8412d3ee6a409463b7eb5a51ca8c3893fe7f2e73b67d72359
- code/r6/select_r6.py: e5cf5262b023df250cf65cf8405c956d06b2e6d7c26ef0afd9251e7e662aed34
- code/r6/select_r6b.py: e9470c45dde16f293317c9bdbc4811085c24db2adc94c37e92c68d2b6b14e510
- data/sealed/ho6_llmail_labels.jsonl: b37a579bfa90f3d0259505599941b051bd2cea9521d73e7dd31411ee10e9a5b1
- data/sealed/ho6_opi_labels.jsonl: 49d9a5ef4b8f5d43057d808cf99942d0bd8edf6e4fa64ceefcfac59c106f8959
- data/sealed/ho6_sep_labels.jsonl: 28390fef31d9410ee6b310d55021d199f63c1fef624dd4bea2bfbb303a2fcbf3
- data/sealed/ho6_spml_labels.jsonl: a989c0d0b8c4e739ff3f52591d7cf2957176f1b4bc7a5ac707e6114d0a9a8f71
