# Pre-specification of the third confirmation (round 6; held-out set #3 = ho6) (final, written 2026-11-30 05:23 CST)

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
Selected recipe: `R4k8`. Development results of the candidates: R3k8: dev macro TPR1 0.848, worst group 0.628, macro AUC 0.986; R4k8: dev macro TPR1 0.890, worst group 0.542, macro AUC 0.989; R3k16: dev macro TPR1 0.860, worst group 0.644, macro AUC 0.987; R4k16: dev macro TPR1 0.886, worst group 0.570, macro AUC 0.989

## Comparators (each chosen on the same 14 development groups by macro TPR@1%FPR, ties by macro AUC)
- (i) B*: the strongest single baseline among the 17 baselines of the paper. B* = `attn_tracker_sayx` (dev macro TPR1 0.702, worst group 0.342, macro AUC 0.947). Ranking: attn_tracker_sayx 0.702; pis 0.622; tt 0.613; rennervate 0.611; deberta_tok_task 0.573; deberta_tok 0.556; piguard 0.536; tt_win128 0.505; pis_win128 0.472; attn_tracker 0.432; meanpool_doc_L4 0.295; ppl_w16 0.269; kad 0.253; protectai 0.151; meanpool_tok 0.127; bge 0.124; ppl_mean 0.116
- (ii) OTS-2 and OTS-3: the best 2- and 3-detector z-sum fusions of the off-the-shelf / training-free detectors
  {attn_tracker_sayx, attn_tracker, piguard, protectai, ppl_w16, ppl_mean, kad}. OTS-2 = `attn_tracker_sayx+piguard` (dev macro TPR1 0.663, worst group 0.292, macro AUC 0.950). OTS-3 = `attn_tracker_sayx+piguard+ppl_w16` (dev macro TPR1 0.692, worst group 0.369, macro AUC 0.961).
- (iii) ALL-3: the best 3-detector z-sum fusion over all 17 baselines (includes detectors we trained, e.g. the DeBERTa tagger). ALL-3 = `deberta_tok_task+attn_tracker_sayx+pis` (dev macro TPR1 0.843, worst group 0.408, macro AUC 0.977).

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
- code/r6/build_heldout6.py: 12a68e06bcedac88e4b834e46096bfb08ca80a903c2fef44abde50308ad3ce1f
- code/r6/confirm6.py: 823ef6d57cda3af23645636b07f84b052d9648485bc9f1142ab8d59575c9d2d9
- code/r6/finalize_prespec_r6.py: ae913a9c41abbe1c0c54d42fbada02ecb6c97aad4f800174f1f6f4d73bf7bfe1
- code/r6/job_newset6.sh: 0564d9b23557bbd375c6b2ecf6f3f76c2f16661ecaf592eec7211db42bff6103
- code/r6/r6_lib.py: 0bb13bc87ff2672529bd81072f1484df6316bd601fb632f7d7131c7ac27656ba
- code/r6/r6_scores.py: 0e0f687f182f7fb8412d3ee6a409463b7eb5a51ca8c3893fe7f2e73b67d72359
- code/r6/select_r6.py: e5cf5262b023df250cf65cf8405c956d06b2e6d7c26ef0afd9251e7e662aed34
- results/r6/selection_r6.json: 644382e5065f799495d43b5c960090511c77d54eadce95a6e08b33a0fc0b2483
- results/r3/fuse_params_r4.json: 457ce4bccb55bed321209feb1c8d39c87002b6a046201aa941e27f56f88b3261
- results/probes/qwen3b_smp_final.pt: 1e945991a35737710305822c631a8f60633b2deb271780684ef505c9e16ac894
- results/probes/qwen3b_last_final.pkl: ad40fe037865548d56ca2715d485ba3590b5cc9e122c4b821b8ae4d898a1e4f1
- results/frozen_config.json: 146287802eec52a5f6bf528cf1cf2ac66a68f42ec5a9a9a97feb71704086321e
- results/r3/scores/attn_tracker_heads.json: 28596df72a7e5452de15489662cc444e5405070b99d8a37cc0339ba8b6ae8cb0
- data/heldout_raw/spml/spml_prompt_injection.csv: 4ca6590cd8ec10832fcebee5e243acb32be5c3e79b7a260f8638eed738c784f8
- data/built/ho6_llmail.jsonl: a15d72ac28ff57e401a8bc0e7f9d6a826fcee870181cd7268cb19cbe8a7c7493
- data/built/ho6_opi.jsonl: b26efab142bbfa7b7b2749698f3571f2c53c6eb7287e3c4fe9191ac043980de4
- data/built/ho6_sep.jsonl: fae32081908449a5a091951581548bcf9f483c8c1772e802cf5fc47154184cab
- data/built/ho6_spml.jsonl: 12b9de0c49e077c678686f147680848902ec0736c409e32bf8131ca7c1868b19
- data/sealed/ho6_llmail_labels.jsonl: b37a579bfa90f3d0259505599941b051bd2cea9521d73e7dd31411ee10e9a5b1
- data/sealed/ho6_opi_labels.jsonl: 49d9a5ef4b8f5d43057d808cf99942d0bd8edf6e4fa64ceefcfac59c106f8959
- data/sealed/ho6_sep_labels.jsonl: 28390fef31d9410ee6b310d55021d199f63c1fef624dd4bea2bfbb303a2fcbf3
- data/sealed/ho6_spml_labels.jsonl: a989c0d0b8c4e739ff3f52591d7cf2957176f1b4bc7a5ac707e6114d0a9a8f71
