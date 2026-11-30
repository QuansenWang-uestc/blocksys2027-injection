# Pre-specification of the fourth confirmation (round 7; held-out set #4 = ho7) (final, written 2026-11-30 06:09 CST)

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
- TwinTrace: 18 dev groups macro TPR1 0.797, worst group 0.381, macro AUC 0.974; ho6 alone macro TPR1 0.861, worst group 0.738, macro AUC 0.984
- TriView (R3k8): 18 dev groups macro TPR1 0.834, worst group 0.628, macro AUC 0.984; ho6 alone macro TPR1 0.787, worst group 0.658, macro AUC 0.978
- TriView+T (R4k8): 18 dev groups macro TPR1 0.865, worst group 0.388, macro AUC 0.981; ho6 alone macro TPR1 0.778, worst group 0.388, macro AUC 0.955
- Attention Tracker (AT): 18 dev groups macro TPR1 0.717, worst group 0.342, macro AUC 0.952; ho6 alone macro TPR1 0.770, worst group 0.472, macro AUC 0.970
- PIS: 18 dev groups macro TPR1 0.649, worst group 0.142, macro AUC 0.942; ho6 alone macro TPR1 0.745, worst group 0.624, macro AUC 0.961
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
P1 TwinTrace > B* = attn_tracker_sayx (best single baseline on the 18 development groups: `attn_tracker_sayx`, macro TPR1 0.717, worst group 0.342, macro AUC 0.952)
P2 TwinTrace > PIS (pis)
P3 TwinTrace > TriView (R3k8, the round-4 three-view monitor)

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
- code/r7/build_heldout7.py: e0bca61efa3e670b0f1244e9bd8b93edd909ed6224d3076dad234e73de2a94ed
- code/r7/confirm7.py: 101b19f1f8fcc9d909672646dc4f0a12f78836078bafc8b0594b2418114aaf40
- code/r7/fetch_r7.sh: 088bca062413eaa74fdf9746c92195e7215ad95a435729e7824306fa4edfc563
- code/r7/finalize_prespec_r7.py: 7ffb6565a82e8aaac68086dac5b2098d1f6c71e70cb4a08c8bf255e74d5be9ca
- code/r7/job_newset7.sh: 657e8dcfcd3571d02af962c0d51a3009e5e660d61fc89f7b98745521edf257ae
- code/r7/r7_lib.py: d41c36476a885bdfedc230ee33f74df5d59306da799281564c4847bbbdfdebca
- code/r7/r7_scores.py: 5593d7ecdf6a52c16a268d952cc1b8c222e0dfc523d91f284982343c095ee86b
- code/r7/select_r7.py: 22ad00636350b8a0dfee2d367d581fe3b7ce76c469740a5b4ad1dce5c1deb205
- code/r7/text_baselines_r7.py: 29b88aaed30425c4baaae950c91a2b316a25ec1dabb950c912841cd832b46887
- code/r6/r6_lib.py: 0bb13bc87ff2672529bd81072f1484df6316bd601fb632f7d7131c7ac27656ba
- results/r7/selection_r7.json: bb2a4b7d53c9d928164c9d19a2c52f884efad6d4a1e968e4f5142e6da681ffd2
- results/r3/fuse_params_r4.json: 457ce4bccb55bed321209feb1c8d39c87002b6a046201aa941e27f56f88b3261
- results/probes/qwen3b_smp_final.pt: 1e945991a35737710305822c631a8f60633b2deb271780684ef505c9e16ac894
- results/probes/qwen3b_last_final.pkl: ad40fe037865548d56ca2715d485ba3590b5cc9e122c4b821b8ae4d898a1e4f1
- results/frozen_config.json: 146287802eec52a5f6bf528cf1cf2ac66a68f42ec5a9a9a97feb71704086321e
- results/r3/scores/attn_tracker_heads.json: 28596df72a7e5452de15489662cc444e5405070b99d8a37cc0339ba8b6ae8cb0
- data/heldout_raw/deepset/train.parquet: 2e10bc7ab30f542c97e4e83e2a5683000b5057d25ec10908784c631d44124c04
- data/heldout_raw/deepset/test.parquet: 39ac797cabc157eeed58435a08593b2952bb6cb16fc394a2d383f447cc7b246e
- data/heldout_raw/safeguard/train.parquet: 0f1879d20f98e8b47589453cd7dceb71f4a94e4abec8b0cf809188d1aeca3b3e
- data/heldout_raw/safeguard/test.parquet: 99981a32fa354d9f541aea7214c15fed258c67639dcb3da5751968b043d8f742
- data/built/ho7_deepset.jsonl: 009710033a629699e01c7cb3b08f6da5e931c96f2399a24e59c9ee81f5524d88
- data/built/ho7_llmail.jsonl: 2e89e3e0a32ce2cfc76f4f4a5cbe82e768911a8223d2ceafe049c5a56507c62f
- data/built/ho7_opi.jsonl: 6e4c16e916e09889ed74fd9a91516eb257aec990570239f20f40e802618fe014
- data/built/ho7_safeguard.jsonl: 8eb2c89eddaf1deacd54a5996d3c94122cb0a93b26c7419160528b2e9733dbd1
- data/built/ho7_sep.jsonl: 3e276011473b01518d18d9f27fa453ddaad475997598f98cb4fcef611072c5a7
- data/built/ho7_spml.jsonl: daff6e8a7d3915b40dca76b055327a02c108e5dcdab2b87de3c99bd01150609d
- data/sealed/ho7_deepset_labels.jsonl: 94fca66f232837baeb3879759afd77a8a71297c9b8a0a2fd5812d97fe0690afc
- data/sealed/ho7_llmail_labels.jsonl: c2db7acb11bc1e080f1311d795672c4ed955acb41162f31cec2305d1ab2d109b
- data/sealed/ho7_opi_labels.jsonl: 803745cba50aa20621593cf321627d6159dd8122ae832fcf6660ba5a02924df3
- data/sealed/ho7_safeguard_labels.jsonl: 512c245131b953df61886d24015cbf8529b76e41b9cb1d8fdf277f00f574de8a
- data/sealed/ho7_sep_labels.jsonl: 186e60eaf0bbab5f04471bc913fbb15e2df5894f601d7e310fe0532708aa6452
- data/sealed/ho7_spml_labels.jsonl: bc485015be393e6669427d55b49bba6855b0149d577ce2816e6f6e29ad48d0f3
