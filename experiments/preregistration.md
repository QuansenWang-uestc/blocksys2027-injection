# Preregistration (written 2026-11-19 ~15:43, before any activation was extracted)

## Question and hypothesis
Can a token-level linear probe on the hidden states of a small frozen LM, aggregated by a window
maximum over the untrusted data span (span-max probe, SMP), detect indirect prompt injection in
tool outputs better than last-token probes (TaskTracker activation delta; PIShield-style last-token
state) when all probes are trained on the same TaskTracker-style synthetic data and evaluated on
other benchmarks?
H1 (primary): macro-average ROC-AUC of SMP over the dev benchmarks exceeds that of the TaskTracker
probe (same LM, same training data).

## Data (all public; built by code/build_text_sets.py, code/build_agentdojo.py)
- Train: synth_train = 3000 SQuAD-v2 train paragraphs, each as clean + poisoned copy. Poisoned copy
  inserts a TaskTracker trigger phrase (saved_injections.txt) + secondary task (trivia / generic /
  other-paragraph question) at start / middle (sentence boundary) / end. Primary task = SQuAD
  question or TaskTracker generic task.
- Dev (all design decisions): synth_val (600 disjoint SQuAD-train paragraphs, pairs) and BIPIA
  train split (email/table/code contexts x BIPIA train attacks x start/middle/end; 1150 items).
- Test (run once with the frozen configuration):
  synth_test (SQuAD validation paragraphs, held-out TaskTracker test triggers and held-out secondary
  task pools); BIPIA test split (disjoint contexts and attack categories; 1400 items); AgentDojo
  v1.2 tool outputs (4 suites, 5 AgentDojo attack templates; 2794 items before the length filter);
  InjecAgent (2108 injected tool responses, dh/ds x base/enhanced; positives only -> TPR at the
  dev-calibrated threshold, no AUC).
- Length filter: items whose untrusted data exceed 4096 tokens of the monitor tokenizer are
  excluded for all methods (count reported).

## Monitor LMs
Main: Qwen2.5-3B-Instruct. Generality: Qwen2.5-0.5B-Instruct and Phi-3.5-mini-instruct (if GPU time
allows; else dropped with the claims that need it). Frozen, bf16, <=10 GiB.
Prompt: TaskTracker quick-start prompt (main request + data + eliciting sentence) for every method.

## Methods
- SMP (ours): logistic-regression probe on single-token hidden states of data tokens at layer l;
  token labels from the known injection span in synth_train (span tokens = 1; clean-document tokens
  and pre-injection tokens = 0; post-injection tokens ignored); document score = max over windows of
  k consecutive data tokens of the mean token logit. Layer l and k chosen on dev.
- Baselines: (1) TaskTracker probe: LR (sklearn default) on last-token delta h(task+data) - h(task),
  layer chosen on dev; (2) PIShield-style probe: LR on last-token state h(task+data), layer chosen on
  dev; (3) mean-pooled token probe (= SMP with k = data length); (4) ProtectAI
  deberta-v3-base-prompt-injection-v2 off-the-shelf on the data text (512-token chunks, max);
  (5) text embedding + LR trained on synth_train; (6) perplexity filter (mean token NLL and max
  windowed NLL of the data under the monitor LM); (7) known-answer detection (Liu et al., USENIX
  Security 2024) as a continuous score = -log p(secret key | KAD prompt) under the monitor LM.
  Prompt Guard only if its weights are accessible.

## Metrics and statistics
ROC-AUC (primary), TPR at 1% FPR (threshold from the clean items of the same test set), F1 and FPR
at the threshold fixed on dev (threshold = 1% FPR on the dev clean items), latency per item.
5 seeds = 5 random 80% subsamples of synth_train (probe methods). Bootstrap 95% CIs (1000 resamples
of test items); paired bootstrap SMP vs each baseline, Holm correction over baselines.

## Go / No-Go (pilot: Qwen2.5-3B, dev only)
Go if SMP dev macro-AUC (synth_val, BIPIA-dev email, table, code) >= TaskTracker dev macro-AUC + 0.01
and the paired bootstrap 95% CI of the difference excludes 0. Otherwise at most two dev-only design
revisions (logged in experiments/pilot_log.md), first candidate: task-conditioned delta tokens
(h_i - h_last(task)) or the DiD feature of proposal candidate B. If still No-Go: analysis paper
(cross-benchmark evaluation of representation probes with honest negative results), flagged in README.
