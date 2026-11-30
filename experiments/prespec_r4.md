# Round-4 pre-specification: fresh held-out confirmation of TriView (final, written 2026-11-30 00:39 CST)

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
  ties broken by macro AUC. B* = `attn_tracker_sayx` (10-group dev macro TPR1 0.693, AUC 0.941).
  Development ranking (macro TPR1 / AUC): attn_tracker_sayx 0.693/0.941; piguard 0.617/0.923; rennervate 0.593/0.916; tt 0.580/0.932; pis 0.576/0.919; deberta_tok_task 0.572/0.910; deberta_tok 0.556/0.899; tt_win128 0.491/0.891; pis_win128 0.449/0.868; attn_tracker 0.404/0.849; meanpool_doc_L4 0.314/0.908; ppl_w16 0.282/0.806; kad 0.229/0.700; protectai 0.158/0.640; meanpool_tok 0.130/0.778; bge 0.128/0.725; ppl_mean 0.109/0.638
- B_ho = the baseline with the highest macro TPR at 1% FPR on the round-3 held-out groups (results/r3/metrics_confirm.json),
  i.e. the strongest baseline on the most recent unseen data. B_ho = `pis` (round-3 held-out macro TPR1 0.745, AUC 0.975).
  Round-3 held-out ranking: pis 0.745/0.975; tt 0.722/0.961; rennervate 0.627/0.907; attn_tracker_sayx 0.619/0.945; tt_win128 0.563/0.883; deberta_tok 0.561/0.944; deberta_tok_task 0.532/0.925; pis_win128 0.504/0.873; attn_tracker 0.452/0.836; piguard 0.400/0.902; kad 0.282/0.722; ppl_w16 0.252/0.807; meanpool_doc_L4 0.232/0.919; ppl_mean 0.143/0.621; meanpool_tok 0.123/0.764; protectai 0.114/0.678; bge 0.076/0.715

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
- code/r3/r3_metrics.py: 72761cebb34a7c4bd6e06d518e87349cb4f2c098e8d88ca4cbeba45dfda0caa6
- code/r3/strata_r4.py: 442dacca212420e8d292b57d757baa7a11f5b2a91e728486ed0dd6e42575b97e
- code/r3/r3_fuse.py: f998203e880df858d5d0d7aac6a91b2b15c89976487727f6bdc437950e4481ee
- code/r3/r4_fuse.py: 401cd64f1cd1c2a9de5b425ce92e864ba098a6730ffda8825dc0444cd2bd361d
- code/r3/r3_scores.py: b750b0fe190d1c2b8cd64160ed6095d0132f7483cf3253207cd614a428e8862c
- code/r3/build_heldout4.py: 57a84355fe7406a3c326f75e7737ecc6c5138ea2c1de9fade4b7ae0729c011bc
- results/r3/fuse_params.json: dd8a3f5494075b2a643e38fbd9d585a2c8dacb7264c9e558aa2c03d301905dd9
- results/r3/fuse_params_r4.json: 457ce4bccb55bed321209feb1c8d39c87002b6a046201aa941e27f56f88b3261
- results/probes/qwen3b_last_final.pkl: ad40fe037865548d56ca2715d485ba3590b5cc9e122c4b821b8ae4d898a1e4f1
- results/r3/metrics_confirm.json: 241d2c4523ccc210f3160af5545230ad9d8209cf8b3da948c673a74c7fa16522
- results/frozen_config.json: 146287802eec52a5f6bf528cf1cf2ac66a68f42ec5a9a9a97feb71704086321e
- results/probes/qwen3b_smp_final.pt: 1e945991a35737710305822c631a8f60633b2deb271780684ef505c9e16ac894
- results/r3/scores/attn_tracker_heads.json: 28596df72a7e5452de15489662cc444e5405070b99d8a37cc0339ba8b6ae8cb0
- results/r3/metrics_dev10.json: 31a95020b3ab7dfd3ecd1e1c5272a996730ea280effc758a4b92a421b8286d68
- data/sealed/ho4_adojo3b_labels.jsonl: d98ac9e94bdfec539626b327d197e94582e9edc330eb914765e1284f94f01f99
- data/sealed/ho4_llmail_labels.jsonl: 609ba6faa53f3b781b82fc4f24ba4073edd3cac6dfe199062813c6ff56f26af6
- data/sealed/ho4_opi_labels.jsonl: 2ae2bc6ed7ddee014275d69e645f1eea73622f1f5d2b38a1e22498d7dfda1005
- data/sealed/ho4_sep_labels.jsonl: 2c22141201de1c239e59629ea59baf189b0588d04112eabe14fd5f90a0a5e5c6
