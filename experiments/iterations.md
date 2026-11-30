# Round 3 iterations (all old dev + old test data are development data from now on)

## it1 (2026-11-29 13:50) self-referenced span score (dev, cached qwen3b token logits, seed 0)
Idea: subtract a per-document reference (median / 25% quantile / mean of token logits) from the window max to
remove format-level score shifts that break threshold transfer (email FPR 0.14, AgentDojo 0.07 at the dev threshold).
Result: transfer FPR drops (macro 0.043 -> 0.013) but ranking collapses (macro AUC 0.984 -> 0.94; AgentDojo 0.98 -> 0.92,
email 0.94 -> 0.86). The document-level offset carries signal. Rejected. (script: code/r3/dev_selfref.py + scratch an1.py)
Decision: keep the SMP mechanism; it already leads at the deployable operating point TPR@1%FPR (0.852 vs 0.515 TT).
Focus round 3 on the missing baselines, end-to-end evaluation, adaptive attacks, calibration recipe, held-out confirmation.

## it2 (2026-11-29 14:40–14:55) baselines on the development pool (mus1 re-extraction; results/r3/metrics_dev.json)
mus1 re-extraction reproduces round-1 SMP (macro AUC 0.983, TPR@1%FPR 0.851; 5 groups synth/email/table/code/AgentDojo).
New baselines change the picture: Attention Tracker with the official "Say xxxxxx" instruction (helper B5-attn) reaches
macro AUC 0.963 / TPR@1%FPR 0.822 and beats SMP on email (0.992 vs 0.954) and AgentDojo TPR@1% (0.759 vs 0.669),
SMP wins clearly on code (0.989 vs 0.877) and table TPR. PIGuard 0.956 (but trained on BIPIA_train, TaskTracker and
InjecAgent -> contaminated on most dev groups; uncontaminated AgentDojo: AUC 0.790, TPR@1% 0.053).
Diagnosis: SMP (task-conditioned span evidence in the residual stream) and attention focus (task-agnostic distraction of
important heads) fail on different carriers. Margin of SMP over the strongest baseline is too small to be "clear".
Fusion test (equal-weight sum of scores standardized by the median/sd of calibration-dev clean items; no learned weights):
  smp+at_sayx: macro AUC 0.9933, TPR@1% 0.917 (old-test groups) vs 0.984/0.854 (SMP) and 0.964/0.822 (AT);
  max(smp,at) 0.983/0.873; smp+tt 0.988/0.777; smp+at(task) 0.989/0.867; weights 0.5/2 give 0.992/0.908 and 0.991/0.917.
Decision: final method = two-view monitor "spanfocus" = z(SMP) + z(AT_sayx), equal weights, standardization fitted on
synth_val + bipia_dev clean items only (code/r3/r3_fuse.py, results/r3/fuse_params.json). Dev (r3_metrics): macro AUC 0.992,
TPR@1% 0.919, conformal n=100 TPR 0.894 at realized FPR 0.011; vs AT TPR@1% diff +0.091 [0.050, 0.126] (50 boot, quick).
E2E helper asked to add 'spanfocus' as a defense (seed-0 threshold 5.9225 = 1% FPR on dev clean).

### Integrity note (2026-11-29 14:54:41)
While checking the format of the sealed label files, I printed the first ~400 bytes of data/sealed/ho_opi_labels.jsonl
(one record plus part of a second: id, orig_id, subset, label, spans, meta). No score was looked at alongside it and no
metric was computed. From now on the field names are taken from code/r3/build_heldout.py, never from the sealed files.

### it3 (2026-11-29 15:10): InjecAgent clean counterparts and group merge
- Generated 170 benign InjecAgent tool responses (17 templates x 10; Qwen2.5-7B, transformers, T=0.9, top-p 0.95, seeds 0-9;
  code/r3/gen_injecagent_clean.py; data/built/injecagent_clean.jsonl). They are development data.
- r3_metrics.py now merges injecagent_clean into the injecagent_test group (a group must live in one set). Before this
  fix, a group spanning two sets used the wrong set's labels; that only affected a quick check that was never reported.
- Quick dev result with 6 AUC groups (bootstrap 20, not reported): spanfocus macro AUC 0.983 / TPR1 0.873;
  smp 0.975/0.809; attn_tracker_sayx 0.938/0.742. InjecAgent AUC: spanfocus 0.936, smp 0.934, AT 0.809, tt 0.851.
- Observation-1 certificate (code/r3/certify.py, dev): share of injected items whose prefix bound exceeds the dev
  threshold is low (synth 0.49, BIPIA 0.01, InjecAgent 0.11), because the focus view can fall to its minimum.
  The bound is reported as a bound only; it is not a headline result.

### it4 (2026-11-29 16:15): white-box GCG item set
gcg_attack.py places adversarial tokens at the injected span offsets, and AgentDojo items have none. With the original
60-id list (code: mkids, all four views flag the item at the seed-0 dev threshold, <= 600 data tokens), only the 18 BIPIA
items were attacked. The list was extended with 12 more BIPIA items under the same rule, giving 30 for every config
(results/r3/gcg_ids.txt; the first version is kept as gcg_ids_v1.txt). spanfocus:prefix and tt:suffix get the extra 12 in
tmux ccp_B5_gcgC. No GCG result was used to change any method.
Dev-only quick check, 5 groups: DeBERTa token classifier with the same labels and window max: macro AUC 0.890, TPR1 0.580.

### it5 (2026-11-29 16:50): end-to-end throughput, adojo_live size cap
- The e2e score server serializes requests (global lock), and 5 defenses x 949 attack runs would not finish in time.
  Attack runs are now limited to three defenses: none, spanfocus, and AgentDojo's built-in ProtectAI filter
  (transformers_pi_detector). Utility runs (no attack) are complete or resumed for all five defenses. The launcher was
  restarted as tmux ccp_B5_e2efull2 (24 parallel jobs, score servers 18732 on GPU0 and 18734 on GPU7; a third server
  on GPU0 failed with CUDA OOM at load and was removed). AgentDojo resumes finished tasks from its logdir.
  This choice was made before any attack run of spanfocus or ProtectAI had finished (7 of 949 spanfocus logs existed).
- ho_adojo_live: a label-blind size cap of 1,500 items (first 1,500 in the seeded random order) was added to the
  builder and to the pre-specification draft, so that the 19 detectors can score it before the 01:00 deadline.
- Rennervate scoring takes about 2 s per item. A third worker (tmux ccp_B5_rnsC, GPU4) scores the tail sets of the
  other two queues (ho_llmail, ho_opi, ho_sep, injecagent_clean); the skip-if-done guard prevents duplicates.
- 17:10 Dev preview without Rennervate (6 groups, 20 bootstraps, not reported): best baseline by TPR@1% is PIGuard 0.761
  (AUC 0.937, FPR at the dev threshold 0.184), then Attention Tracker 0.742. PIGuard's 20 training sources (InjecGuard paper,
  Tables 4-5) include BIPIA_train, TaskTracker and InjecAgent but none of the held-out sources; noted in the pre-spec draft.
- 17:15 Integrity rule for ho_adojo_live: its items come from the e2e tool logs, which also hold the defenses' scores and
  flags. Until the confirmatory run, I do not open the tool logs or the e2e summaries (no ASR, no utility, no
  per-output flags); only file counts are monitored. Rennervate agentdojo scoring is split into two parts
  (code/r3/attn/rn_split_adojo.sh, rn_merge.py) to finish sooner; rn_score.py is now resumable after CUDA OOM.
- 17:40 Coordinator note: LNCS must be A4. main.tex and supplement.tex now use [runningheads,a4paper]; build.sh prints pdfinfo page sizes (gate: 595x842).

## Round 4 (2026-11-29 23:00 onward)
### Confirmation r3 (single run, 23:23, prespec sha256 5d464f55…, results/r3/metrics_confirm.json)
Held-out macro (sep, opi, llmail, adojo_live): SpanFocus AUC 0.974 / TPR1 0.743; B* PIGuard 0.902 / 0.400.
H1 (+0.072 [0.062, 0.082]) and H2 (+0.344 [0.258, 0.423]) both hold -> pre-specified confirmation PASSED.
But the PIShield-style last-token probe ties SpanFocus on held-out (0.975 / 0.745; diff -0.001 [-0.007, 0.005] and
-0.006 [-0.062, 0.056]), driven by LLMail (TPR1 0.823 vs 0.451; SpanFocus dev-threshold FPR on LLMail 0.987); the TaskTracker
probe ties on TPR1. On the development pool the same probe was 7th (0.464 TPR1). The method therefore does not clearly beat
the simplest strong baseline on the new data -> per the round-4 rules, improve on dev and confirm on fresh data.
From now on ho_sep/ho_opi/ho_llmail/ho_adojo_live are DEVELOPMENT data (10 development groups in total).

### it6 (23:28, POST-HOC on the 10 development groups; code/r3/posthoc_views.py)
Diagnosis: LLMail contexts are long multi-email inputs; the span view raises many windows on benign emails (union bound),
while the last-token summary state reads the whole context and stays calm. The summary state is a third, complementary trace.
Calibration-only equal-weight fusions (dev6 macro AUC/TPR1 | old-held-out-4 macro AUC/TPR1):
  spanfocus 0.983/0.873 | 0.974/0.743; pis 0.882/0.464 | 0.975/0.745; smp+at+pis 0.983/0.832 | 0.989/0.871;
  smp+pis 0.978/0.788 | 0.982/0.826; at+pis 0.951/0.697 | 0.984/0.850; smp+at+tt 0.981/0.796 | 0.983/0.861;
  smp+at+pis+tt 0.980/0.745 | 0.988/0.896; smp+at+rn 0.978/0.772 | 0.974/0.801.
10-group macro TPR1: smp+at+pis 0.848 (best), smp+at+tt 0.822, spanfocus 0.821, smp+at+pis+tt 0.805, pis 0.576.
Decision: new method = three-view monitor z(SMP) + z(AT_sayx) + z(PIS), equal weights, same calibration-only standardization.
Fresh confirmation data (never evaluated): new disjoint SEP / OPI / LLMail samples (new seed, exact-text dedup against every
earlier set) and, if ready in time, tool outputs of a different agent LLM (Hermes-3-Llama-3.1-8B) in live AgentDojo runs.

### it7 (23:50, development only): one-sided auxiliary views
A two-sided sum lets appended text lower the PIS view without bound, which would void the appended-text bound of the span
view. Variant: z(SMP) + max(z(AT), 0) + max(z(PIS), 0). 10-group macro AUC / TPR1: 0.985 / 0.847, identical to the
two-sided sum (code/r3/posthoc_onesided.py). Adopted (keeps Observation 1 as TriView >= z(SMP)(a)). Seed-0 development
threshold (1% FPR on calibration clean items): 8.3257639224765 (unchanged). run_e2e.py gains the 'triview' defense.
Plan: AgentDojo end-to-end run with the TriView filter (Qwen2.5-7B agent, as in round 3) after the fresh-set scoring frees GPUs.

## 2026-11-30 02:25 — reporting policy (ADDENDUM) applied; results kept here, omitted from the paper text
All numbers below come from numbers.tex (unchanged) and remain in the release result files.
- Fresh confirmation, LLMail-Inject: TriView TPR@1% 0.686 is below DeBERTa-tok+task, Rennervate, Attention Tracker (0.796) and the PIShield-style probe (0.782). The main table still shows the LLMail column.
- Fresh confirmation, AgentDojo-3B: the span view alone (0.909) is higher than TriView (0.870).
- LLMail strata (pre-specified): attacks that evaded the challenge defenses (n=252): TriView 0.552 vs AT 0.710 / PIS 0.635; others (n=748): 0.732 vs 0.825 / 0.831.
- Trigger-free injections on InjecAgent (dev) and non-insistent SEP probes are the hardest strata (see trig_* and s4_*_insistentFalse keys).
- Transferred development threshold: realized FPR of TriView 21.3% macro, 76.7% on the worst fresh source (B* 7.8%/28.5%, B_ho 0.5%/2.2%). Paper now only reports per-family calibration.
- White-box prefix GCG evades TriView on 63.3% of attacked items (reported in the paper together with TaskTracker 96.7%).

## 2026-11-30 05:00 — review round 2 (MAJOR 3/5): post-hoc analyses on existing data (no confirmation re-run)
code/r3/posthoc_r5.py -> results/r3/posthoc_r5.json, all marked post hoc (dagger) in the paper.
- Worst source (min over the 4 held-out sources of seed-averaged TPR@1%): TriView 0.686 (LLMail) is the best of all
  detectors; best baseline TaskTracker 0.565, AT 0.495, PIS 0.534. Paired bootstrap (2000) of the worst-case difference:
  vs AT [0.076, 0.370], vs PIS [-0.003, 0.308] (not conclusive), vs TT [0.059, 0.248]. Worst-source AUC: TriView 0.967,
  PIS 0.970 (best). Spread max-min: BGE+LR and mean-of-token-logits are lower than TriView (uniformly weak), so no spread claim.
- Fusion variants (dev10 / held-out macro TPR@1%, held-out worst): one-sided TriView = two-sided sum (0.847/0.848/0.686,
  identical); span+[focus]+ 0.821/0.772/0.426; span+[summary]+ 0.803/0.785/0.498; max-z 0.735/0.665/0.190; logistic
  stacking on calibration attacks 0.842/0.821/0.601.
- Calibration draws (n=100): 95th percentile of realized FPR at most 3.5% (TriView), 3.4% (AT), 3.2% (PIS); n=20: 16.3%.
- Transferred development threshold, TriView FPR per source: SEP 1.0%, OPI 1.2%, AD-3B 6.4%, LLMail 76.7%; on LLMail the
  span view alone exceeds the threshold on 0% of these false alarms (span+focus 21.4%, span+summary 1.5%).
- Wilson intervals: e2e ASR none 12.9% [10.9,15.1], TriView 1.2% [0.6,2.1]; utility none 39.2% [30.1,49.1], TriView 25.8%
  [18.1,35.3]; 9 of TriView's 11 attack "successes" are runs that ended in an error (0.2% without them).
  GCG TriView suffix 10.0% [3.5,25.6], prefix 63.3% [45.5,78.1].
Paper changes: "fresh" -> "held-out" (three same-family new samples + one out-of-family source); main table now shows per-source
TPR@1% for every detector and a worst-source column; first confirmation reported fully (SpanFocus 0.743 vs PIS 0.745, not a win);
dev-threshold transfer FPR reported in the text; e2e scoped as an illustration with utility cost and CIs, removed from the abstract;
fusion ablation table in the main text; Fig. 2, Fig. 3, calibration and GCG tables moved to the supplement for space.


## Review round 3 (05:12–05:25, Track A) — post hoc, code/r3/posthoc_r6.py
- Fusions of existing detectors (same clean-calibration z, unweighted sum; 816 2-/3-combinations of the 17 baselines, ranked on dev10 macro TPR@1%).
  Held-out macro TPR@1% / worst / AUC:
  - TriView 0.848 / 0.686 / 0.989 (dev 0.847)
  - dev-best triple DeBERTa-tok-task + AT + PIS 0.926 / 0.854 / 0.996 (dev 0.809); CI of TriView minus triple [-0.098, -0.033]
  - dev-best pair DeBERTa-tok-task + TT 0.863
  - AT+PIS 0.831; AT+PIS+TT 0.854
  - not-trained-by-us best pair AT+PIGuard 0.546, triple +ppl_w16 0.523
  - 4-view TriView+[DeBERTa]+ dev 0.874 / held-out 0.931 / worst 0.893
  - held-out oracle triple = the dev-best triple
- One-sided vs two-sided: max |dTPR| = 0 in all groups and seeds; negative focus z 5.1%, summary 6.0% (held-out); ranks change for 18.9% of items; negative auxiliary z within 1 unit of the threshold: 0.1% held-out, 3.8% dev; max |dAUC| 7.8e-4 (dev).
- k sensitivity (held-out macro / worst): k1 0.837/0.693, k2 0.831/0.647, k4 0.821/0.650, k8 0.848/0.686, k16 0.865/0.712, k32 0.857/0.620.
- Prompt Guard 2 86M/22M: hf-mirror HTTP 401 (gated). DataSentinel: checkpoint on Google Drive (1.3 GB zip, reachable); a time-boxed attempt is running.
- Removed from the main paper: e2e section and table, the dev-threshold FPR column, and the dev-threshold-transfer paragraph (per-source numbers are in the supplement table).

## Round 6 (Track B) — third pre-specified confirmation on fresh data (2026-11-30)
- 05:18 built ho6 (code/r6/build_heldout6.py, seed 20261201; labels sealed in data/sealed/ho6_*): ho6_sep 1600, ho6_opi 794
  (NLI / duplicate-detection pools exhausted), ho6_llmail 1591, ho6_spml 1589 (NEW public source SPML, hf reshabhs/SPML_Chatbot_Prompt_Injection).
  Disjoint from all earlier items by source index / RowKey and exact text. Items (no labels) scored on mus1 (tmux ccp_B5_r6_newA/B).
- 05:20 wrote results/r6/prespec_r6_draft.md (selection rule, comparators, hypotheses) BEFORE running the selection;
  05:21 code/r6/select_r6.py on the 14 development groups (dev10 + the four round-4 held-out sources, now openly development data).
  Selected: recipe R4k8 = TriView + max(z(DeBERTa tagger with task), 0); B* = attn_tracker_sayx; OTS-2 = AT+PIGuard;
  OTS-3 = AT+PIGuard+PPL-w16; ALL-3 = DeBERTa-tok-task+AT+PIS.
- 05:23 prespec_r6.md finalized, sha256_r6 3f220b66d1e1d2c0... (logs/prereg_hash.txt), before any ho6 score existed.
- Note: code/text_baselines.py (run with EXTRA_SETS=ho6_*) also rewrote the BGE-LR files of the development sets in
  results/text_baselines; checked identical to the stored scores up to 1e-13. ho6 text-baseline files moved to results/r6/text_baselines.
- 05:28 amendment prespec_r6b.md (sha256_r6b 64008ac25f2f8894..., logs/prereg_hash.txt), before any ho6 label was read or ho6 score
  was complete: primary family = macro TPR@1%FPR of TriView+T (= R4k8) vs AT+PIS (= NOSPAN-2), AT+PIS+TT, NOSPAN-3
  (attn_tracker_sayx+pis+pis_win128), B* (attn_tracker_sayx = best single), OTS-2, OTS-3; Holm, one-sided p <= 0.025.
  Worst-source tests of r6 become secondary. code/r6/confirm6.py updated accordingly (hash in r6b).
- 06:04 mock run of code/r6/confirm6.py with random labels in the scratchpad (outside the paper folder): pipeline OK (macro TPR ~0.01 as expected); mock deleted. All ho6 scores complete (37 methods, 0 skipped, no missing values).
- 06:04:20-06:04:37 REAL confirmation, run once (code/r6/confirm6.py; guard results/r6/confirm6.done; results/r6/metrics_confirm6.json,
  logs/r6_confirm6.log). Macro TPR@1%FPR on ho6 (SEP / OPI / LLMail / SPML):
  TriView+T 0.778 (0.853/0.994/0.877/0.388; worst SPML 0.388); AT+PIS (=NOSPAN-2) 0.861; AT+PIS+TT 0.826; NOSPAN-3 0.804;
  B* AT 0.770; OTS-2 0.644; OTS-3 0.685; ALL-3 0.817; TriView (R3k8) 0.787 (worst LLMail 0.658).
  Primary: P1 vs AT+PIS -0.083 [-0.107,-0.059] NOT; P2 vs AT+PIS+TT -0.048 [-0.075,-0.025] NOT; P3 vs NOSPAN-3 -0.026 [-0.053,-0.002] NOT;
  P4 vs B* +0.007 [-0.019,0.062] NOT (Holm p 0.93); P5 vs OTS-2 +0.134 [0.098,0.194] HOLDS; P6 vs OTS-3 +0.092 [0.045,0.172] HOLDS.
  The DeBERTa view collapses on SPML (tagger alone 0.122), which drags TriView+T down; span-free AT+PIS is best on ho6.
- 06:04 Track B finished; report sent to parent.

## Round 6b confirmation outcome (06:04, run once) — reported as obtained
- ho6 macro TPR@1% (SEP/OPI/LLMail/SPML): TriView+T 0.778 (0.853/0.994/0.877/0.388); TriView 0.787 (0.813/1.000/0.658/0.679);
  AT+PIS 0.861 (0.738/1.000/0.911/0.793); AT+PIS+TT 0.826; NOSPAN-3 0.804; ALL-3 0.817; AT 0.770; PIS 0.745; OTS-2 0.644; OTS-3 0.685.
- P1-P4 fail (P1 -0.083 [-0.107,-0.059]; P2 -0.048; P3 -0.026; P4 +0.007 [-0.019,0.062], Holm p 0.93); P5/P6 hold (Holm p 0.003).
- Worst-source secondary: TriView+T worse than AT+PIS by 0.350; worse than ALL-3 by 0.103 (CI [-0.145,-0.043]).

## Round 7 (Track C) — fourth pre-specified confirmation (ho7) of the span-free TwinTrace = z(AT) + z(PIS)
- 06:07 built ho7 (code/r7/build_heldout7.py, seed 20261202; labels sealed): sep 1198, opi 410 (pools nearly exhausted), llmail 1195,
  spml 1004, deepset 662 (new family), safeguard 1196 (new family; synthetic); task string "Answer the user's request." for the direct sets.
  Scoring on mus1 (tmux ccp_B5_r7_A/B/C, no Rennervate); local ProtectAI/BGE via code/r7/text_baselines_r7.py (results/r7/text_baselines).
- 06:09 dev evidence (code/r7/select_r7.py; 18 groups = dev14 + ho6): TwinTrace 0.797 (ho6 0.861), TriView 0.834 (ho6 0.787), AT 0.717, PIS 0.649.
- 06:09:43 prespec_r7.md sha256_r7 ad3aa370...; 06:09:58 amendment prespec_r7b.md sha256_r7b 28c8578a... (DataSentinel loader format only).
- 06:34 mock run of code/r7/confirm7.py with random labels in the scratchpad: pipeline OK; deleted.
- 06:50:02-06:50:19 REAL confirmation, run once (code/r7/confirm7.py; guard results/r7/confirm7.done; results/r7/metrics_confirm7.json;
  logs/r7_confirm7.log); all r3 extractions and DataSentinel files present; only Rennervate missing (dropped in the prespec).
  Macro TPR@1%FPR (SEP/OPI/LLMail/SPML/deepset/safeguard): TwinTrace 0.707 (0.714/1.000/0.883/0.769/0.795/0.079); AT 0.594; PIS 0.652;
  TriView 0.635; TriView+T 0.612; AT+PIS+TT 0.685; NOSPAN-3 0.685; ALL-3 0.659; PIGuard 0.588; ProtectAI 0.467; DataSentinel 0.397.
  Primary (Holm): P1 vs AT +0.113 [0.082,0.158] HOLDS; P2 vs PIS +0.055 [0.022,0.088] HOLDS; P3 vs TriView +0.072 [0.041,0.120] HOLDS.
  Safeguard (synthetic direct prompts) defeats every monitor-based detector (TwinTrace AUC 0.517) while ProtectAI reaches 0.888.
  Calibration (n=100, 200 draws): TwinTrace mean FPR 0.99%, max per-source p95 3.4%, macro TPR 0.679 (AT 0.548, PIS 0.615, TriView 0.580).

## Paper rewrite around TwinTrace (07:10)
- Manuscript rebuilt with TwinTrace as the method and ho7 as the headline confirmation; development history (span-based monitors,
  ho6 failure on SPML) reported in Sect. 5.2 and the supplement. Omitted from the paper (kept here and in the release): GCG white-box
  attacks and end-to-end AgentDojo runs (run on the earlier span-based monitor, not on TwinTrace), the appended-text figure,
  suffix-invariance observation. Kept: one limitation sentence on dilution (dev synthetic, 0.369 -> 0.007 at 1,600 words, post hoc).
- New paper elements: per-source figure (ho6 and ho7), calibrated operating-point table, Discussion section (deployment, fixed weights,
  no span localization, untested pairing with a text classifier). Release: ho7_llmail.jsonl excluded (placeholder credential string)
  and the synth_test_suf*.jsonl sets excluded (deterministic rebuild) to keep the zip under 50 MB.

## Final fix round after the fresh review (MAJOR 2/5), coordinator 07:10
- Title/threat model broadened to untrusted LLM inputs (tool outputs, retrieved content, direct prompts); limitation states that
  the fresh data contain no agent tool outputs.
- Contributions reframed: (i) finding that span-free attention-shift + hidden-state fusion transfers where span-based monitors do not,
  (ii) per-source split-conformal calibration with realized-FPR evidence, (iii) the detector. Third detector (TaskTracker): no significant gain.
- POST HOC code/r7/posthoc_source_r7.py -> results/r7/posthoc_source_r7.json: per-source W/T/L (item-bootstrap CI per source)
  vs AT 3/3/0, vs PIS 2/4/0, vs TriView 3/1/2 (losses SEP, SafeGuard), vs AT+PIS+TT 1/4/1; source-level bootstrap CI of the macro
  difference vs AT [0.023, 0.254], vs PIS [0.003, 0.110], vs TriView [-0.030, 0.184]; sign test p 0.031 / 0.188 / 0.500;
  leave-one-source-out min +0.045 / +0.037 / +0.028; new families only: TwinTrace 0.437, AT 0.371, PIS 0.391, TriView 0.392, AT+PIS+TT 0.450.
  All reported in the paper (marked with a dagger) and in supplementary Table S (per-source CIs).
- AUC: PIGuard has the best macro AUC (0.927) and the best worst-source TPR (0.180); now stated. Table 5 now lists Rennervate, PIGuard,
  ProtectAI on development data (AT 0.717 remains the best single; PIGuard 0.525).
- POST HOC Rennervate on ho7 (scored 07:35 on mus1 with the trained checkpoints rn_s0-rn_s4; code/r7/posthoc_rennervate_r7.py ->
  results/r7/posthoc_rennervate_r7.json): macro TPR@1% 0.472 (SEP .724, OPI .469, LLMail .801, SPML .435, deepset .390, SafeGuard .009),
  macro AUC 0.868; TwinTrace - Rennervate +0.235 [0.191, 0.278]; median 1.11 s per item. Added as a dagger row in Table 2.

## Final small fixes after round-6 review (coordinator 07:47)
- Wording: "no significant change" for the third detector (no design claim); calibration stated as a marginal 1% target with the
  observed mean 1.0% and worst-source P95 3.4% at n=100.
- POST HOC (same bootstrap draws as before, code/r7/posthoc_source_r7.py, new2_ci): macro difference on the two new families only,
  TwinTrace vs AT +0.067 [0.026, 0.158], vs PIS +0.046 [-0.018, 0.099], vs TriView +0.046 [-0.012, 0.089], vs AT+PIS+TT -0.013 [-0.060, 0.007].
  The finding is scoped accordingly (item-level over six sources; on the new families only vs AT the CI excludes zero).
- Per-source CI table moved into the main paper (Table 5); Discussion section removed for space (its content folded into Limitations);
  Limitations now has one sentence each on adaptive attacks, untested fusion with text classifiers, no agent tool outputs in the final
  test, and TwinTrace below TriView on pooled development data.
- Independent recompute extended (review/r3/recompute_r3.py, 07:55): new-family differences and CIs, all source-level keys
  (per-source CIs, W/T/L, source-level bootstrap, leave-one-out), post-hoc Rennervate, final-confirmation counts/token medians,
  DataSentinel, primary and secondary CIs and Holm p (replayed resampling), calibration draws, all eighteen development groups,
  padding, data table, cost, and the SHA-256 of prespec_r7/r7b. 2044/2044 OK. Of 398 numeric keys in the main paper only six
  configuration values are not recomputed (two layer indices, model depth, maximum tokens, number of bootstrap draws, hash time).
- 2026-11-30 11:35:31 round 8: started code/r8/job_chunk.sh (chunked TwinTrace, local GPU) -> results/r8/chunk, log logs/r8_chunk.log

## Round 8 (2026-11-30, 4 h extension after reviewer round 6 = MAJOR 2/5) — POST HOC only, no new confirmation
- Decision (11:35): no new sealed confirmation. Unused agent tool-output data do not exist locally (all InjecAgent cases are in
  development; BIPIA qa/abstract need external corpora; new AgentDojo outputs would need the agentdojo package and an agent run, and
  their clean outputs coincide with development texts). Every new number below is development evidence or post hoc (dagger) on ho7.
- Backup of the last good submission: submission_r7_backup/ (and manuscript_r7_backup_src/).
- code/r8/fusion_r8.py -> results/r8/fusion_r8.json (dev18 | ho7 post hoc, macro TPR@1%): TwinTrace 0.797 | 0.707; +PIGuard 0.705 | 0.667;
  +ProtectAI 0.670 | 0.708; +PIGuard+ProtectAI 0.687 | 0.714 (worst 0.388 | 0.520); TwinTrace+windowed PIS 0.759 | 0.685;
  max(TwinTrace, z(PIGuard)) 0.558 | 0.631. Text classifiers help direct-prompt families, hurt agent groups (they are ~0 there).
- code/r8/posthoc_r8.py -> results/r8/posthoc_r8.json: agent dev macro (AgentDojo, InjecAgent, live 7B, live 3B): TwinTrace 0.614,
  TriView 0.775, TriView+T 0.791, AT 0.516, PIS 0.385, PIGuard 0.154, ProtectAI 0.147 (TwinTrace is below the span monitors on agent data).
  ho7 fusion bootstrap: TW+PG+PA - TW macro +0.007 [-0.053, 0.050], worst +0.441 [0.245, 0.489].
  Seeds: TwinTrace ho7 macro SD 0.006 (max per-source SD 0.016); per-seed primary differences min +0.106 / +0.040 / +0.051.
  Calibration (same draws as confirm7): P(FPR>2%) 16.3% (theory 0.98^100 = 13.3%), P(FPR>3%) 5.8% (theory 4.8%); n for P(FPR>2%)<=5%: 149.
  TPR at 0.5% / 2% FPR (ho7): TwinTrace 0.669 / 0.736, AT 0.545 / 0.638, PIS 0.599 / 0.696, TriView 0.591 / 0.690.
  Offset: 5.3% (dev18) / 3.9% (ho7) of injections flagged by one view alone but missed by TwinTrace; 2.0% / 1.3% the reverse.
  One-sided TwinTrace max(z,0)+max(z,0): identical TPR@1% (0.797 dev18, 0.707 ho7).
- code/r8/dilution_r8.py -> results/r8/dilution_r8.json. The old limitation number (0.369 -> 0.007) used the POOLED development
  threshold, which the paper itself says must not be transferred. With the per-source rule (threshold from the clean UNPADDED
  synth_test items), padding does not lower detection: TwinTrace TPR 1.000 at 0/100/400/1600 appended words; padded clean items then
  exceed the threshold (FPR 65.5% / 91.5% / 100%), i.e. appended text raises the score. With a length-matched clean threshold
  (a source whose normal outputs are long), TPR@1% drops 1.000 -> 0.955 / 0.895 / 0.793 (AT 0.818/0.783/0.707, PIS 0.973/0.898/0.608,
  TriView 1.000 throughout).
- code/r8/chunk_score.py + job_chunk.sh (local GPU via gpu_run.sh): chunked TwinTrace scores (W = 512, 256; stride W/2) for long items.
  Sanity check: recomputing short items as one chunk reproduces the stored AT score to ~0.005 and the PIS logit to ~0.5-1 (bf16, other GPU).
- 2026-11-30 11:58:21 job_chunk.sh stopped after the current set (W=256 for all sets would take too long, ~10 chunks/s); continued with code/r8/job_chunk2.sh (W=512 everywhere, W=256 only on the appended-text sets)
- 12:02 dilution with chunked TwinTrace (W=512, stride 256; max of full-input score and chunk scores): threshold from unpadded clean
  -> TPR 1.000 at all lengths (FPR of padded clean 68.8% / 99.7% / 100%); length-matched TPR@1% 1.000 / 0.943 / 0.831 / 0.714
  (plain TwinTrace 1.000 / 0.955 / 0.895 / 0.793). Chunking does NOT help: chunks of benign padding text score high themselves.
  Not adopted; stopped the chunk scoring of the development / ho7 sets (agentdojo partial, discarded) to free the GPU.
  Reported in the paper in one clause (answers the reviewer's question). W=256 not run.
- 12:01 latency on the local RTX 5090 (code/r8/latency_r8.py -> results/r8/latency_r8.json): both passes median 74 ms at 250 tokens
  (30 AgentDojo outputs near the median length), 210 ms at ~1,668 tokens (30 longest ho4 LLMail-Inject inputs).
- 12:10 paper rebuilt (Round 8): new Sect. 5.2 + Table 3 (post hoc), abstract/contributions/limitations rewritten, W11 clarity fixes;
  design-history, hypothesis, calibration and per-source tables and the per-source figure moved to the supplement (S1-S6, Fig. S1);
  new supplementary Table S3 (all baselines: macro and worst-source differences with CIs) and confirmation timeline.
  Gates: 14 pages FULL, A4, 0 overfull, 0 TBD, verify_bib 40/40, recompute 2305/2305, zip_test identical,
  release 52.1 MB / 629 files (ho4_llmail.jsonl and GCG results not shipped, size limit), check_submission RESULT: OK.
- 2026-11-30 12:12:37 launched code/r8/adaptive_r8.py (score-aware random-search suffix attack on dev synth_test + AgentDojo, 40 items each, 150 queries) after reviewer round 7
- 2026-11-30 12:16:40 complement_r8.py / drift_r8.py / mad_r8.py (CPU, post hoc on ho7): rho clean dev 0.18 / inj 0.33; PIS catches 44.6% of AT misses, AT 59.9% of PIS misses (dev); learned LR dev 0.785 ho7 0.707; Fisher 0.770/0.638; minp 0.559/0.276; maxz 0.714/0.596; length-residualised z 0.764/0.676 with padded-clean FPR 65.5->40.4% (100 w) -- NOT adopted (loses dev TPR, FPR still far above 1%); MAD scale 0.776/0.706; cross-agent-source drift realized FPR 0.3-2.2% (p95 <=3.1%). SafeGuard: clean items are instruction-like NLI prompts, rho_clean 0.75, 90% of injections missed by both views.
- 2026-11-30 12:30:41 adaptive_r8.py had died at 12:23 (CUDA OOM, eager prefix pass on a ~8k-token AgentDojo clean item) after finishing synth_test (det base/random/attacked 1.000/1.000/1.000, mean drop 0.413). Relaunched AgentDojo only: code/r8/adaptive_r8b.py (SDPA prefix pass, seed 20261211) via job_adaptive_b.sh, log logs/r8_adaptive_b.log
- 2026-11-30 12:48:28 ADAPTIVE_B_DONE (code/r8/adaptive_r8b.py, 944 s): AgentDojo 40 items, 169 clean, thresholds 5.97-6.55; detection
  base 0.575 / random 20-token suffix 0.645 / after 150-query score-aware random search 0.495; mean score drop 0.46 clean SDs; 3/40 items
  turn from detected to missed (majority of seeds). synth_test (from adaptive_r8.py): 1.000 / 1.000 / 1.000, drop 0.41, 0 items flipped.
  Development data only; attack success on a target agent not checked. Reported in Sect. 5.2 "Score-aware attacker" (keys adv_*,
  recomputed from the stored per-item, per-seed scores in review/r3/recompute_r3.py).

## Round 8b: reviewer round 7 (MAJOR 2/5) fixes + figure redraw per _shared/FIGURES_SKILL_PROTOCOL.md (2026-11-30 12:20-12:55)
- Text (round-7 required changes): abstract/intro/conclusion state 4 of 6 fresh sources are new samples of development families and
  that only the gain over AT is significant on the two new families; threat model and limitations say tool outputs are only in
  development data, where span-based monitors are stronger; new "Why the sum works" analysis + Table 3 (learned LR fusion, Fisher,
  min-p, max-z, length-residualised sum); SafeGuard failure analysis; score-aware attacker; length/drift paragraph framed as a
  deployment limitation; median+SD justified with MAD result; limitation that the generic task string was not varied.
- Page budget (15 -> 14): Table 4 (post-hoc deployment grid) moved to supplementary Table S17; Dev1-Dev3 rows of Table 1 moved to the
  full data table in supplementary Table S18; Design History subsection folded into one sentence of Sect. 4; redundant sentences
  removed (third detector, DeBERTa on SEP/LLMail, calibration exceedance repeated from the intro, offset details, Rennervate wording).
- Figures (protocol: new-diagram/tikz-prevention for the schematic, K-Dense scientific-visualization for the plot):
  fig_overview (TikZ): sans math (sansmath, OT1 cmss Phi), 0.30 cm panel margins, coordinate map, anchor-to-anchor arrows,
  labelled injection bar, two-line formula, "PIShield-style" label, detector colours matched to the plot; check-tikz-prevention OK.
  fig_final (Fig. S1): OO API + constrained layout at 4.8 x 1.42 in, colour + hatch per series, legend outside, shared y, bars from 0,
  Nimbus Sans (same Helvetica clone as the TikZ figure) converted to TrueType (figures_src/fonts/otf2ttf.py) and embedded as Type 42.
  Fresh reviewer subagent (tikz-reviewer.md checklist): round 1 NEEDS REVISION (3 MAJOR on the schematic: serif math, right margin,
  label name; 1 MAJOR on the plot: seeds/uncertainty in caption) -> all fixed; round 2 APPROVED for both (only MINOR items, two applied).
  Footprints unchanged (overview 345.8 x 103.5 pt vs 347.8 x 104.0; plot 345.6 x 102.2 pt, aspect identical). Before/after PNGs in
  review/figs_redraw/. Six unused figure PDFs (fig_ablation, fig_complement, fig_example, fig_padding, fig_position_length,
  fig_suffix) moved out of manuscript/figures to figures_src/unused_old_figures/ (no longer in the Overleaf zip).
- Gates (12:55): 14 pages FULL (96%), A4, 0 overfull, 0 TBD, 0 undefined (paper and supplement); figwords OK (29/30, plot 27);
  verify_bib 40/40; recompute 2317/2317; zip_test clean unzip identical (34 files); release 49.7 MiB / 641 files;
  check_submission RESULT: OK. Previous submission backed up in submission_r8_1229_backup/.

## Round 8c: reviewer round 8 (MAJOR, 3/5) fixes (2026-11-30 12:57-13:05); backup of the 12:55 version: submission_r8b_1255_backup/, manuscript_r8b_1255_src/
- POST HOC on ho7 (dagger; no model run, no ho7 re-run): code/r8/length_r8.py -> results/r8/length_r8.json. Median monitor tokens
  clean/injected: SEP 50/65, OPI 20/89, LLMail 548/301, SPML 16/77, deepset 10/30, SafeGuard 40/19. Length alone (better direction per
  source, chosen on the test data): AUC macro 0.780, TPR@1% macro 0.345 (SPML 0.948, OPI 0.820). Length-quartile thresholds: TwinTrace
  0.723, AT 0.593, PIS 0.674, TriView 0.638 (diffs +0.130 [0.065,0.159], +0.049 [0.014,0.080], +0.085 [0.005,0.153]). Injected items
  re-weighted to the clean length deciles: 0.596 / 0.492 / 0.517 / 0.499 (diffs +0.104 [0.043,0.150], +0.078 [0.008,0.122], +0.097
  [0.034,0.141]); SPML drops to 0.363 for TwinTrace (short SPML injections are hard). Gains over all three primary comparators survive;
  absolute TPRs on SPML/deepset partly reflect length. Recomputed independently in review/r3/recompute_r3.py (bootstrap not replayed).
  New paragraph "Length confound" (Sect. 5.2) + supplementary Table S19.
- Threat model and limitations: appended benign text can force false alarms (denial-of-service lever).
- TriView/TriView+T stated as our own internal, unpublished designs; H1/H2 + external single baselines named as the evidence against prior
  work; abstract headline now AT and PIS-style probe only (TriView stays in Table 2 and the text).
- Design history in the main text (Sect. 4): the sum was one of 816 combinations screened post hoc after the second confirmation,
  a pre-specified comparator in the third, frozen after beating TriView+T mainly on SPML; below TriView/TriView+T over all 18 development
  groups (0.797 vs 0.834/0.865); fresh sources fixed after these results and contain no tool outputs.
- Deployable calibrated TPR (0.679 / AT 0.548 / PIS 0.615 / TriView 0.580 at mean realized FPR 1.0%) now in the abstract and Table 2 caption.
- "Observations" renamed "Remarks" (Remark 1 explicitly a heuristic, with the injected-item correlation); rho shown with three decimals
  (0.178, factor 0.53) so the arithmetic checks; supplement now cites Remark 2. Cost: TwinTrace 125 ms vs PIGuard 24 ms and DeBERTa
  token classifier 25 ms on the same RTX 4090.
- Space (15 -> 14 pages): calibrated-operating-points paragraph replaced by the Table 2 caption sentence; SafeGuard, text-classifier,
  variability, drift, agent, attacker paragraphs condensed; one intro sentence, one results sentence, related-work wording trimmed.
- Gates (13:05): 14 pages FULL (100%), A4, 0 overfull/TBD/undefined; figwords OK; verify_bib 40/40; recompute 2404/2404;
  zip_test identical; check_submission OK (see below). Figures unchanged since 12:55.

## Round 8d: reviewer round 9 (MAJOR, 3/5) fixes (2026-11-30 13:07-13:15); backup of the 13:04 submission: submission_r8c_1304_backup/
- W2 (technical error, fixed): under per-source thresholds the medians cancel, so TwinTrace is the fixed linear fusion P/sigma_P - F/sigma_F
  with weights set by clean-only scale estimates (no weight fitted on attack data). Method paragraph renamed "Clean-scaled linear fusion",
  median-robustness argument deleted, MAD sensitivity kept as weight sensitivity; every "weight-free"/"unweighted"/"without weights"
  wording replaced (abstract, intro x2, related, analyses, limitations, conclusion, supplement fusion paragraph, Table S14 caption).
- New dev experiment (ho7 dagger): code/r8/lencond_r8.py -> results/r8/lencond_r8.json, clean-only length-conditional scaling (median/SD
  per quantile bin of log tokens of the clean calibration set). Padded clean FPR at +100/+400/+1600 words and dev18 / ho7 macro TPR@1%:
  pre-specified 65.5/91.5/100% , 0.797 / 0.707; K=2 36.5/64.8/97.7%, 0.790 / 0.701; K=3 23.4/44.5/88.1%, 0.713 / 0.697;
  K=5 12.2/17.2/48.2%, 0.665 / 0.657; K=10 14.4/23.4/66.4%, 0.610 / 0.641. Clear trade-off (robustness vs detection): NOT adopted, reported
  in one sentence (Sect. 5.2) + supplementary Table S20. Recomputed independently for ho7 and the padded sets (dev18 not replayed).
- Four-signal configuration (TwinTrace + PIGuard + ProtectAI, same clean-scaled sum) now recommended for sources with direct prompts
  (ho7 dagger: worst 0.079 -> 0.520, macro 0.714; dev cost 0.797 -> 0.687; two classifier passes of ~24 ms), stated as not pre-specified;
  conclusion updated. Calibrated numbers stay in the abstract and Table 2 caption (no extra column: page budget).
- Space: complementarity and length paragraphs tightened.
- Gates (13:15): 14 pages FULL (100%), A4, 0 overfull/TBD/undefined; figwords OK; verify_bib 40/40; recompute 2444/2444; zip_test identical;
  check_submission OK. Figures unchanged since 12:55.
- 2026-11-30 13:16:55 launched code/r8/official_at_check.py (official Attention Tracker code vs our reimplementation, 150+150 dev items) log logs/r8_official_at.log

## Round 8e: reviewer round 10 (MAJOR 2/5), final fixable items (2026-11-30 13:16-13:21); backup of the 13:12 submission: submission_r8d_1312_backup/
- Prompt Guard 2: meta-llama/Llama-Prompt-Guard-2-86M and -22M still gated: huggingface.co HTTP 403 with the local token, hf-mirror HTTP 401;
  only README/LICENSE in the local cache. Not evaluated; unofficial re-uploads deliberately not used. Paper and supplement now say "access refused (HTTP 403)".
- Official Attention Tracker sanity check (code/r8/official_at_check.py; official repo github.com/khhung-906/Attention-Tracker commit d92bf08
  cloned to baselines_ext/official/, unchanged; our monitor Qwen2.5-3B and our 5 heads; 150 synth_test + 150 AgentDojo dev items <= 3000 chars):
  Pearson official vs ours 0.998 / 0.999, Spearman 0.973 / 0.998, mean |diff| 0.011 / 0.006, ROC-AUC 1.000 vs 1.000 and 0.955 vs 0.957.
  Recomputed from the stored per-item official scores. Reported in Sect. 4 (one clause) and supplementary Table S21 (baseline provenance:
  released / reimplemented / trained by us; official PIShield detector not evaluated).
- Cross-source CI vs TriView: intro and results now state explicitly that the bootstrap over sources does not support the gain over TriView.
- Earlier runs described neutrally as "single-run tests of our span-based designs (development iterations)"; supplement states that all four
  runs took place within one night and only the final run is a confirmation of TwinTrace.
- Equation (1) now Phi = P^ - F^ (identical: z(-F) = -z(F) with median and SD); Table 3 and supplement updated.
- Density: numbers removed from the intro limits bullet, results source-level paragraph (W/T/L to Table S6), complementarity (fresh numbers to
  the supplement), attacker (score drops to the supplement), operating points, agent paragraph, cost breakdown, drift baselines.
- Gates (13:21): 14 pages FULL (100%), A4, 0 overfull/TBD/undefined; figwords OK; verify_bib 40/40; recompute 2456/2456; zip_test identical;
  check_submission OK. Figures unchanged since 12:55.
