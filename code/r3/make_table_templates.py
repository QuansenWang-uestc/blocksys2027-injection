"""Writes the static LaTeX table templates (cells are \\rescell keys filled by write_numbers_r3.py)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
ROWS = [('triview', '\\method\\ (ours)'), ('spanfocus', '\\quad span + focus views (\\twoview)'), ('smp', '\\quad span view only (\\smp)'), None,
        ('deberta_tok_task', 'DeBERTa token cls.\\ + task'), ('deberta_tok', 'DeBERTa token cls.'),
        ('rennervate', 'Rennervate (reimpl.)'), ('attn_tracker_sayx', 'Attention Tracker (= focus view)'), ('attn_tracker', 'Attention Tracker, task instr.'), None,
        ('tt', 'TaskTracker probe'), ('tt_win', 'TaskTracker, windowed'), ('pis', 'PIShield-style probe'), ('pis_win', 'PIShield-style, windowed'),
        ('meanpool_doc', 'Mean-pool probe (doc.\\ labels)'), ('meanpool_tok', 'Mean of token logits'), None,
        ('piguard', 'PIGuard'), ('protectai', 'ProtectAI v2'), ('bge', 'BGE + LR'),
        ('ppl_w16', 'Perplexity (window)'), ('ppl_mean', 'Perplexity (mean)'), ('kad', 'Known-answer')]
MAIN_DROP = {'deberta_tok', 'attn_tracker', 'tt_win', 'pis_win', 'meanpool_tok', 'ppl_mean', 'bge'}
def table(prefix, groups, gnames, label, caption, sep='2.6pt', fit=False, rows=None):
    cols = 'l' + 'c' * (len(groups) + 4)
    out = ['\\begin{table}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}', '\\scriptsize', f'\\setlength{{\\tabcolsep}}{{{sep}}}',
           ('\\resizebox{\\textwidth}{!}{' if fit else '') + f'\\begin{{tabular}}{{@{{}}{cols}@{{}}}}', '\\toprule',
           f' & \\multicolumn{{{len(groups) + 1}}}{{c}}{{ROC-AUC}} & TPR@1\\% & Calib. & FPR \\\\',
           f'\\cmidrule(lr){{2-{len(groups) + 2}}}',
           'Detector & ' + ' & '.join(gnames) + ' & Macro & macro & TPR & dev.\\ thr. \\\\', '\\midrule']
    for r in (rows or ROWS):
        if r is None: out.append('\\midrule'); continue
        m, name = r
        cells = [f'\\rescell{{{prefix}auc_{m}_{g}}}' for g in groups] + [f'\\rescell{{{prefix}auc_{m}_macro}}', f'\\rescell{{{prefix}tpr1_{m}_macro}}',
                 f'\\rescell{{{prefix}cal_{m}_tpr}}', f'\\rescell{{{prefix}fprdev_{m}_macro}}']
        out.append(f'\\ifcsname res@{prefix}auc_{m}_macro\\endcsname {name} & ' + ' & '.join(cells) + ' \\\\ \\fi')
    out += ['\\bottomrule', '\\end{tabular}' + ('}' if fit else ''), '\\end{table}']
    return '\n'.join(out) + '\n'
def main_table(rows):
    G4 = ['sep', 'opi', 'llmail', 'adojo3b']
    out = ['\\begin{table}[t]', '\\centering',
           '\\caption{Held-out confirmation (single run after the pre-specification; mean over five seeds for trained detectors, $\\pm$: standard deviation over the seeds). '
           'TPR@1\\%: threshold at 1\\% FPR on each source\'s own clean items. Worst$^\\dagger$: lowest per-source TPR@1\\% '
           '(post hoc). Calib.\\ TPR: macro detection rate with the threshold set to the maximum of 100 clean outputs of the same source '
           '(mean realized FPR \\rescell{h4cal_triview_fpr_100} for \\method; 95th percentile over calibration draws at most \\rescell{ph_calp95_triview_100} on any source). '
           'Bold: best over all detectors. Seven weaker baseline variants are in the supplementary table.}',
           '\\label{tab:heldout}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.6pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lcccccccc@{}}', '\\toprule',
           ' & \\multicolumn{6}{c}{TPR@1\\%} & ROC-AUC & Calib. \\\\', '\\cmidrule(lr){2-7}',
           'Detector & SEP & OPI & LLMail & AD-3B & Macro & Worst$^\\dagger$ & macro & TPR \\\\', '\\midrule']
    for r in rows:
        if r is None: out.append('\\midrule'); continue
        m, name = r
        cells = [f'\\rescell{{h4p_tpr1_{g}_{m}}}' for g in G4] + [f'\\rescell{{h4_tpr1_{m}_macro}}', f'\\rescell{{h4p_worst_{m}}}',
                 f'\\rescell{{h4_auc_{m}_macro}}', f'\\rescell{{h4_cal_{m}_tpr}}']
        out.append(f'\\ifcsname res@h4_auc_{m}_macro\\endcsname {name} & ' + ' & '.join(cells) + ' \\\\ \\fi')
    out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    return '\n'.join(out) + '\n'
(ROOT / 'supplementary/tab_s_heldout_tpr.tex').write_text(main_table([r for r in ROWS if r is None or r[0] not in MAIN_DROP]).replace('\\label{tab:heldout}', '\\label{tab:s_heldout_tpr}').replace('Held-out confirmation (single run', 'Second confirmation of \\method\\ (single run'))
(ROOT / 'supplementary/tab_s_heldout4.tex').write_text(table('h4_', ['sep', 'opi', 'llmail', 'adojo3b'], ['SEP', 'OPI', 'LLMail', 'AD-3B'], 'tab:s_heldout4',
    'Held-out confirmation with all baselines and variants (single run): per-source ROC-AUC, macro ROC-AUC and TPR@1\\%, calibrated TPR (n=100) and FPR at the transferred development threshold.', fit=True))
(ROOT / 'supplementary/tab_s_heldout3.tex').write_text(table('ho_', ['sep', 'opi', 'llmail', 'adojolive'], ['SEP', 'OPI', 'LLMail', 'AD-live'], 'tab:s_heldout3',
    'First confirmation (two-view \\twoview, pre-specified before TriView existed; single run). Columns: ROC-AUC per source and macro; macro TPR at 1\\% FPR (threshold from the clean items of each source); TPR and FPR at the threshold fixed on the calibration sets. These four sources are development data for TriView.', fit=True))
(ROOT / 'supplementary/tab_s_dev10.tex').write_text(table('d10_', ['synth', 'email', 'table', 'code', 'adojo', 'injecagent', 'sep', 'opi', 'llmail', 'adojolive'],
    ['Syn.', 'Email', 'Table', 'Code', 'ADojo', 'InjecA.', 'SEP$_1$', 'OPI$_1$', 'LLM.$_1$', 'AD-live'], 'tab:s_dev10',
    'Development pool of TriView: six earlier groups and the four sources of the first confirmation (subscript 1). Columns: ROC-AUC per source and macro; macro TPR at 1\\% FPR (threshold from the clean items of each source); TPR and FPR at the threshold fixed on the calibration sets; macro values average the ten groups.', sep='1.6pt', fit=True))
print('ok')

# deployable operating points (held-out): conformal calibration with n clean outputs per source, and the transferred dev threshold
CALM = [('triview', '\\method\\ (ours)'), ('spanfocus', '\\quad span + focus (\\twoview)'), ('bstar', 'B$^*$: \\res{h4_bstar_name}'),
        ('bho', 'B$_{\\mathrm{ho}}$: \\res{h4_bho_name}')]
out = ['\\begin{table}[t]', '\\centering',
       '\\caption{Deployable operating points on the held-out sources: the threshold is the maximum score of $n$ clean outputs drawn from the same source, and the FPR is measured on its other clean outputs, '
       'so the FPR bound of Remark~2 of the main paper is $1/(n+1)$. Macro over sources, mean over seeds and 200 calibration draws.}',
       '\\label{tab:calib}', '\\scriptsize', '\\setlength{\\tabcolsep}{4pt}', '\\begin{tabular}{@{}lcccccc@{}}', '\\toprule',
       ' & \\multicolumn{2}{c}{$n=20$ (bound 4.8\\%)} & \\multicolumn{2}{c}{$n=50$ (2.0\\%)} & \\multicolumn{2}{c}{$n=100$ (1.0\\%)} \\\\',
       '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}',
       'Detector & FPR & TPR & FPR & TPR & FPR & TPR \\\\', '\\midrule']
for m, name in CALM:
    c = [f'\\rescell{{h4cal_{m}_fpr_{n}}} & \\rescell{{h4cal_{m}_tpr_{n}}}' for n in [20, 50, 100]]
    out.append(f'{name} & ' + ' & '.join(c) + ' \\\\')
out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(ROOT / 'supplementary/tab_s_calib.tex').write_text('\n'.join(out) + '\n')

# white-box GCG
out = ['\\begin{table}[t]', '\\centering',
       '\\caption{White-box GCG against each detector (20 inserted tokens, 60 steps, 30 development injections). Share of attacked items whose score ends at or below the development threshold, with Wilson 95\\% intervals.}',
       '\\label{tab:gcg}', '\\scriptsize', '\\begin{tabular}{@{}lcc@{}}', '\\toprule', 'Detector attacked & Suffix (after injection) & Prefix (before injection) \\\\', '\\midrule']
for m, name in [('triview', '\\method'), ('spanfocus', '\\twoview\\ (span + focus)'), ('smp', '\\smp\\ (span view)'), ('tt', 'TaskTracker probe')]:
    out.append(f'\\ifcsname res@gcg_evade_{m}_suffix\\endcsname {name} & \\rescell{{gcg_evade_{m}_suffix}}\\% \\rescell{{gcg_ci_{m}_suffix}} & \\rescell{{gcg_evade_{m}_prefix}}\\% \\rescell{{gcg_ci_{m}_prefix}} \\\\ \\fi')
out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(ROOT / 'supplementary/tab_s_gcg.tex').write_text('\n'.join(out) + '\n')
# end-to-end AgentDojo
out = ['\\begin{table}[t]', '\\centering',
       '\\caption{End-to-end AgentDojo v1.2 runs with a Qwen2.5-7B-Instruct agent (a development setting), filters at their development thresholds. Utility: share of the 97 user tasks solved without attack; under attack: share solved during the 949 attack runs; ASR: share of attack runs in which the injection task succeeded (AgentDojo counts runs that end in an error as successes). Wilson 95\\% intervals in brackets. FP blocks: clean tool outputs withheld per utility run (TaskTracker probe \\rescell{e2e_fpb_tt}, \\smp\\ \\rescell{e2e_fpb_smp}; utility runs only).}',
       '\\label{tab:e2e}', '\\scriptsize', '\\setlength{\\tabcolsep}{3.5pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lcccc@{}}', '\\toprule',
       'Tool-output filter & Utility & Utility under attack & ASR & FP blocks \\\\', '\\midrule']
for m, name in [('none', 'No defense'), ('transformers_pi_detector', 'ProtectAI filter (built-in)'), ('spanfocus', '\\twoview\\ (span + focus)'), ('triview', '\\method')]:
    att = (f'\\rescell{{e2e_uatt_{m}}} {{\\tiny \\rescell{{e2e_uattci_{m}}}}} & \\rescell{{e2e_asr_{m}}} {{\\tiny \\rescell{{e2e_asrci_{m}}}}}') if m in ('none', 'transformers_pi_detector', 'spanfocus', 'triview') else '-- & --'
    row = f'{name} & \\rescell{{e2e_util_{m}}} {{\\tiny \\rescell{{e2e_utilci_{m}}}}} & {att} & \\rescell{{e2e_fpb_{m}}} \\\\'
    out.append(f'\\ifcsname res@e2e_util_{m}\\endcsname {row} \\fi' if m == 'triview' else row)
out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
pass  # the e2e table is no longer part of the paper (numbers kept in experiments/iterations.md)

# supplementary tables
FV = [('span', 'Span view (\\smp)'), ('focus', 'Focus view (Attention Tracker)'), ('ours', '\\textbf{$z$(span) + $z$(focus) (\\method)}'),
      ('max', '$\\max$($z$(span), $z$(focus))'), ('half', '$z$(span) + 0.5\\,$z$(focus)'), ('two', '$z$(span) + 2\\,$z$(focus)'),
      ('attask', '$z$(span) + $z$(Attention Tracker, task instr.)'), ('smptt', '$z$(span) + $z$(TaskTracker probe)'), ('attt', '$z$(focus) + $z$(TaskTracker probe)')]
out = ['\\begin{table}[h]', '\\centering', '\\caption{Fusion variants on the development pool (macro over the six development groups, mean over seeds). Each view is standardized on clean calibration items.}',
       '\\label{tab:s_fusion}', '\\scriptsize', '\\begin{tabular}{@{}lcc@{}}', '\\toprule', 'Variant & ROC-AUC & TPR@1\\% \\\\', '\\midrule']
out += [f'{n} & \\rescell{{fv_auc_{k}}} & \\rescell{{fv_tpr1_{k}}} \\\\' for k, n in FV]
out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(ROOT / 'supplementary/tab_s_fusion.tex').write_text('\n'.join(out) + '\n')
SM = [('spanfocus', '\\twoview'), ('smp', 'Span view (\\smp)'), ('attn_tracker_sayx', 'Attention Tracker'), ('tt', 'TaskTracker probe'), ('piguard', 'PIGuard')]
SU = ['workspace', 'travel', 'banking', 'slack']; TP = ['importantinstructions', 'ignoreprevious', 'systemmessage', 'injecagent', 'direct']
out = ['\\begin{table}[h]', '\\centering', '\\caption{Development AgentDojo outputs per suite (ROC-AUC with the suite\'s clean outputs; clean/injected counts in the header) and TPR at 1\\% FPR per attack template (threshold from all AgentDojo clean outputs). Mean over seeds.}',
       '\\label{tab:s_suite}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.2pt}', '\\begin{tabular}{@{}lcccc@{\\hspace{4pt}}ccccc@{}}', '\\toprule',
       ' & \\multicolumn{4}{c}{ROC-AUC per suite} & \\multicolumn{5}{c}{TPR@1\\% per template} \\\\', '\\cmidrule(lr){2-5}\\cmidrule(l){6-10}',
       'Detector & ' + ' & '.join(f'{s.capitalize()}' for s in SU) + ' & important & ignore & system & InjecA. & direct \\\\',
       ' & ' + ' & '.join(f'\\rescell{{suite_n_{s}}}' for s in SU) + ' & ' + ' & '.join(f'\\rescell{{tpl_n_{t}}}' for t in TP) + ' \\\\', '\\midrule']
for m, n in SM:
    out.append(f'{n} & ' + ' & '.join(f'\\rescell{{suite_auc_{m}_{s}}}' for s in SU) + ' & ' + ' & '.join(f'\\rescell{{tpl_tpr1_{m}_{t}}}' for t in TP) + ' \\\\')
out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(ROOT / 'supplementary/tab_s_suite.tex').write_text('\n'.join(out) + '\n')

# post-hoc fusion ablation (code/r3/posthoc_r5.py): development pool and held-out sources
FV = [('spanpfocusp', 'span + [focus]$_+$ (\\twoview)'), ('spanpsummaryp', 'span + [summary]$_+$'),
      ('triview', 'span + [focus]$_+$ + [summary]$_+$ (\\method)'), None,
      ('sum2', 'Two-sided sum span + focus + summary'), ('maxz', 'Maximum of the three views'), ('stack', 'Logistic stacking (calib.\\ attacks)')]
out = ['\\begin{table}[t]', '\\centering',
       '\\caption{Fusion rules for the three views$^\\dagger$ (post hoc), all views standardized on clean calibration outputs (single views: held-out table of the main paper). Macro TPR@1\\% over the ten development groups and the four held-out sources, the held-out worst source, and the held-out macro ROC-AUC. $[x]_+=\\max(x,0)$.}',
       '\\label{tab:fusion5}', '\\scriptsize', '\\setlength{\\tabcolsep}{4pt}', '\\begin{tabular}{@{}lcccc@{}}', '\\toprule',
       ' & Dev. & \\multicolumn{3}{c}{Held-out} \\\\', '\\cmidrule(lr){2-2}\\cmidrule(lr){3-5}',
       'Score & TPR@1\\% & TPR@1\\% & Worst & AUC \\\\', '\\midrule']
for r in FV:
    if r is None: out.append('\\midrule'); continue
    k, name = r
    out.append(f'{name} & \\rescell{{fv5_dev10_{k}_tpr1}} & \\rescell{{fv5_heldout_{k}_tpr1}} & \\rescell{{fv5_heldout_{k}_min_tpr1}} & \\rescell{{fv5_heldout_{k}_auc}} \\\\')
out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(ROOT / 'supplementary/tab_s_fusion5.tex').write_text('\n'.join(out) + '\n')

# post-hoc fusion table (code/r3/posthoc_r6.py): the recipe, partial recipes, z-sums of existing detectors, other fusion rules
F6 = [('ph6:triview', '\\method\\ (pre-specified)'),
      ('ph6:fourview', '\\methodT: \\method\\ + [DeBERTa cls.]$_+$'),
      ('ph6:best3', 'DeBERTa cls.\\ + AT + PIShield (best triple)$^\\ddagger$'),
      ('ph6:best2', 'DeBERTa cls.\\ + TaskTracker (best pair)$^\\ddagger$'),
      ('ph6:atpis', 'AT + PIShield-style$^\\ddagger$'),
      ('ph6:atpistt', 'AT + PIShield-style + TaskTracker$^\\ddagger$'),
      ('ph6:ots2', 'AT + PIGuard (best pair, off the shelf)'),
      ('ph6:ots3', 'AT + PIGuard + perplexity (best triple, off the shelf)')]
out = ['\\begin{table}[t]', '\\centering',
       '\\caption{Post-hoc fusion analysis$^\\dagger$ of the second confirmation, which led to \\methodT. All scores standardized on the same clean calibration outputs; existing detectors summed with clean-SD scaling only (no fitted weights). '
       'Dev.: macro TPR@1\\% over the ten development groups at that time (used to select the best pairs and triples among \\rescell{ph6_ncombos} combinations); '
       'Dev$_2$: the four sources of the second confirmation (macro TPR@1\\%, worst source, macro ROC-AUC) and the bootstrap 95\\% CI of \\method\\ minus the row. '
       '$^\\ddagger$: contains a detector trained by us. AT: Attention Tracker.}',
       '\\label{tab:fusion6}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lccccc@{}}', '\\toprule',
       ' & Dev. & \\multicolumn{4}{c}{Dev$_2$} \\\\', '\\cmidrule(lr){2-2}\\cmidrule(lr){3-6}',
       'Score & TPR@1\\% & TPR@1\\% & Worst & AUC & \\method\\ $-$ row \\\\', '\\midrule']
for k, name in F6:
    src, t = k.split(':')
    c = [f'\\rescell{{ph6_{t}_dev10_tpr1}}', f'\\rescell{{ph6_{t}_heldout_tpr1}}', f'\\rescell{{ph6_{t}_heldout_min_tpr1}}', f'\\rescell{{ph6_{t}_heldout_auc}}',
         ('--' if t == 'triview' else f'\\rescell{{ph6_{t}_d}} {{\\scriptsize\\rescell{{ph6_{t}_ci}}}}')]
    out.append(f'{name} & ' + ' & '.join(c) + ' \\\\')
    if t in ('fourview', 'best2'): out.append('\\midrule')
out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
(ROOT / 'manuscript/tab_fusion6.tex').write_text('\n'.join(out) + '\n')

# third confirmation (ho6): results table and hypotheses table (cells filled after the single run)
C6R = [('tvt', '\\methodT\\ (ours)'), ('tv', '\\method\\ (three views)'), None,
       ('all3', 'DeBERTa cls.\\ + AT + PIShield-style$^\\ddagger$'), ('atpis', 'AT + PIShield-style$^\\ddagger$'),
       ('atpistt', 'AT + PIShield-style + TaskTracker$^\\ddagger$'), ('nospan3', 'AT + PIShield-style + PIShield win.$^\\ddagger$'),
       ('ots2', 'AT + PIGuard'), ('ots3', 'AT + PIGuard + perplexity (win.)'), None,
       ('bstar', 'Attention Tracker (AT; B$^*$)'), ('pis', 'PIShield-style probe$^\\ddagger$'), ('tt', 'TaskTracker probe$^\\ddagger$'),
       ('rennervate', 'Rennervate (reimpl.)$^\\ddagger$'), ('deberta_tok_task', 'DeBERTa token cls.\\ + task$^\\ddagger$'),
       ('piguard', 'PIGuard'), ('protectai', 'ProtectAI v2'), ('kad', 'Known-answer')]
def c6_table(rows, label, caption, path):
    out = ['\\begin{table}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}', '\\footnotesize', '\\setlength{\\tabcolsep}{3.2pt}',
           '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lccccccc@{}}', '\\toprule', ' & \\multicolumn{6}{c}{TPR@1\\%} & ROC-AUC \\\\', '\\cmidrule(lr){2-7}',
           'Detector & SEP & OPI & LLMail & SPML & Macro & Worst & macro \\\\', '\\midrule']
    for r in rows:
        if r is None: out.append('\\midrule'); continue
        t, name = r
        out.append(f'{name} & ' + ' & '.join(f'\\rescell{{c6_{c}_{t}}}' for c in ['sep', 'opi', 'llmail', 'spml', 'macro', 'worst', 'auc']) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    (ROOT / path).write_text('\n'.join(out) + '\n')
c6_table(C6R, 'tab:c6', 'Third confirmation on four fresh sources (single run after the pre-specification; mean over five seeds for trained detectors). '
         'TPR@1\\%: threshold at 1\\% FPR on each source\'s own clean items; Worst: lowest per-source TPR@1\\%. Middle block: $z$-sum fusions of existing detectors, '
         'each fixed in the pre-specification after selection on development data. $^\\ddagger$: trained by us on the synthetic set. Bold: best in the column. All baselines are in the supplementary material.',
         'manuscript/tab_c6.tex')
C6ALL = [('tvt', '\\methodT'), ('tv', '\\method'), None] + [(t, n) for t, n in [
    ('deberta_tok_task', 'DeBERTa token cls.\\ + task'), ('deberta_tok', 'DeBERTa token cls.'), ('rennervate', 'Rennervate (reimpl.)'),
    ('bstar', 'Attention Tracker'), ('attn_tracker', 'Attention Tracker, task instr.'), ('tt', 'TaskTracker probe'), ('tt_win', 'TaskTracker, windowed'),
    ('pis', 'PIShield-style probe'), ('pis_win', 'PIShield-style, windowed'), ('meanpool_doc', 'Mean-pool probe (doc.\\ labels)'), ('meanpool_tok', 'Mean of token logits'),
    ('piguard', 'PIGuard'), ('protectai', 'ProtectAI v2'), ('bge', 'BGE + LR'), ('ppl_w16', 'Perplexity (window)'), ('ppl_mean', 'Perplexity (mean)'), ('kad', 'Known-answer')]]
c6_table(C6ALL, 'tab:s_c6', 'Third confirmation (\\methodT; single run): all baselines. TPR@1\\% at 1\\% FPR on each source\'s own clean items; mean over five seeds.', 'supplementary/tab_s_c6.tex')
HYP = [('p1', 'AT + PIShield-style (= best pair without a span view)', 'atpis'), ('p2', 'AT + PIShield-style + TaskTracker', 'atpistt'),
       ('p3', 'Best triple without a span view', 'nospan3'), ('p4', 'Attention Tracker (B$^*$, best single)', 'bstar'),
       ('p5', 'Best pair, off the shelf', 'ots2'), ('p6', 'Best triple, off the shelf', 'ots3')]
out = ['\\begin{table}[!tb]', '\\centering',
       '\\caption{Pre-specified primary hypotheses \\methodT\\ $>$ comparator in macro TPR@1\\% on the fresh sources: point difference, 95\\% paired bootstrap interval, and Holm-adjusted one-sided $p$ (a hypothesis holds if $p\\le0.025$). Right: the pre-specified secondary comparison of the worst source.}',
       '\\label{tab:c6h}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}llccccc@{}}', '\\toprule',
       ' & & \\multicolumn{4}{c}{Macro TPR@1\\% (primary)} & Worst source \\\\', '\\cmidrule(lr){3-6}\\cmidrule(l){7-7}',
       ' & Comparator & $\\Delta$ & 95\\% CI & $p_{\\mathrm{Holm}}$ & Holds & $\\Delta$ [95\\% CI] \\\\', '\\midrule']
for h, name, t in HYP:
    out.append(f'P{h[1]} & {name} & \\rescell{{c6_{h}_diff}} & \\rescell{{c6_{h}_ci}} & \\rescell{{c6_{h}_pholm}} & \\rescell{{c6_{h}_holds}} & \\rescell{{c6_d_worst_{t}}} \\rescell{{c6_ci_worst_{t}}} \\\\')
out += ['\\midrule', f'S & DeBERTa cls.\\ + AT + PIShield-style (secondary) & \\rescell{{c6_d_macro_all3}} & \\rescell{{c6_ci_macro_all3}} & -- & -- & \\rescell{{c6_d_worst_all3}} \\rescell{{c6_ci_worst_all3}} \\\\',
        '\\bottomrule', '\\end{tabular}}', '\\end{table}']
(ROOT / 'manuscript/tab_c6h.tex').write_text('\n'.join(out) + '\n')

# design history (development evidence): pooled development data and the third confirmation (ho6), where SPML was a new family
HIST = [('twintrace', 'atpis', '\\methodTT\\ ($z$(AT) + $z$(PIShield-style))'), None,
        ('triview', 'tv', 'TriView: + span probe, one-sided'), ('triviewT', 'tvt', 'TriView+T: + DeBERTa token classifier'),
        ('all3', 'all3', 'DeBERTa token classifier + AT + PIShield-style'), None,
        ('attn_tracker_sayx', 'bstar', 'Attention Tracker (AT)'), ('pis', 'pis', 'PIShield-style probe'),
        ('deberta_tok_task', 'deberta_tok_task', 'DeBERTa token classifier alone')]
out = ['\\begin{table}[!tb]', '\\centering',
       '\\caption{Design history. Left: macro and worst-group TPR@1\\% over all \\rescell{dt_ngroups} development groups (including the sources of the earlier confirmations). '
       'Right: the earlier confirmation on SEP, OPI, LLMail-Inject, and the then-new SPML family, where the span-based monitors lost to the span-free fusion. Mean over five seeds.}',
       '\\label{tab:history}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lcc@{\\hspace{6pt}}ccccc@{}}', '\\toprule',
       ' & \\multicolumn{2}{c}{All development} & \\multicolumn{5}{c}{Earlier confirmation (TPR@1\\%)} \\\\', '\\cmidrule(lr){2-3}\\cmidrule(l){4-8}',
       'Detector & Macro & Worst & SEP & OPI & LLMail & SPML & Macro \\\\', '\\midrule']
for r in HIST:
    if r is None: out.append('\\midrule'); continue
    dk, ck, name = r
    out.append(f'{name} & \\rescell{{dt_macro_tpr1_{dk}}} & \\rescell{{dt_worst_tpr1_{dk}}} & ' + ' & '.join(f'\\rescell{{c6_{g}_{ck}_t}}' for g in ['sep', 'opi', 'llmail', 'spml', 'macro']) + ' \\\\')
out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
(ROOT / 'supplementary/tab_s_history.tex').write_text('\n'.join(out).replace('[!tb]', '[h]') + '\n')

# final confirmation (ho7): TwinTrace
S7 = ['sep', 'opi', 'llmail', 'spml', 'deepset', 'safeguard']; S7N = ['SEP', 'OPI', 'LLMail', 'SPML', 'deepset', 'SafeG.']
C7R = [('tw', '\\textbf{\\methodTT\\ (ours)}$^\\ddagger$'), None,
       ('bstar', 'Attention Tracker (focus view alone)'), ('pisx', 'PIShield-style probe (summary view alone)$^\\ddagger$'),
       ('tt', 'TaskTracker probe$^\\ddagger$'), ('deberta_tok_task', 'DeBERTa token cls.\\ + task$^\\ddagger$'), ('piguard', 'PIGuard'), ('protectai', 'ProtectAI v2'),
       ('kad', 'Known-answer detection'), ('datasentinel', 'DataSentinel'), ('rnph', 'Rennervate (reimpl.)$^{\\ddagger\\dagger}$'), None,
       ('tv', 'TriView (span-based)$^\\ddagger$'), ('tvt', 'TriView+T (span-based)$^\\ddagger$'), ('atpistt', 'AT + PIShield-style + TaskTracker$^\\ddagger$'),
       ('all3', 'DeBERTa cls.\\ + AT + PIShield-style$^\\ddagger$')]
def c7_table(rows, label, caption, path, size='\\scriptsize'):
    out = ['\\begin{table}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}', size, '\\setlength{\\tabcolsep}{2.6pt}',
           '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lccccccccc@{}}', '\\toprule', ' & \\multicolumn{8}{c}{TPR@1\\%} & ROC-AUC \\\\', '\\cmidrule(lr){2-9}',
           'Detector & ' + ' & '.join(S7N) + ' & Macro & Worst & macro \\\\', '\\midrule']
    for r in rows:
        if r is None: out.append('\\midrule'); continue
        t, name = r
        out.append(f'\\ifcsname res@c7_macro_{t}\\endcsname {name} & ' + ' & '.join(f'\\rescell{{c7_{c}_{t}}}' for c in S7 + ['macro', 'worst', 'auc']) + ' \\\\ \\fi')
    out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    (ROOT / path).write_text('\n'.join(out) + '\n')
c7_table(C7R, 'tab:c7', 'Final confirmation on six fresh sources (single run after the pre-specification; mean over five seeds for trained detectors). '
         'TPR@1\\%: threshold at 1\\% FPR on each source\'s own clean items (oracle); with deployable thresholds (maximum of 100 clean inputs per source, mean realized FPR \\res{c7cal_fpr_tw}) the macro TPR is \\res{c7cal_tpr_tw} for \\methodTT, \\res{c7cal_tpr_bstar} for Attention Tracker, \\res{c7cal_tpr_pisx} for the PIShield-style probe, and \\res{c7cal_tpr_tv} for TriView (supplementary Table~S4). Worst: lowest per-source TPR@1\\%. Bottom block: monitors and fusions explored during development, including our own unpublished span-based designs (secondary). '
         '$^\\ddagger$: trained by us on the synthetic set; $^\\dagger$: scored after the confirmation (post hoc). Bold: best in the column. All baselines with differences and CIs: supplementary Tables~S1--S3.',
         'manuscript/tab_c7.tex')
C7ALL = [('tw', '\\methodTT'), None] + [(t, n) for t, n in [
    ('deberta_tok_task', 'DeBERTa token cls.\\ + task'), ('deberta_tok', 'DeBERTa token cls.'), ('rnph', 'Rennervate (reimpl.)$^\\dagger$'),
    ('bstar', 'Attention Tracker'), ('attn_tracker', 'Attention Tracker, task instr.'), ('tt', 'TaskTracker probe'), ('tt_win', 'TaskTracker, windowed'),
    ('pisx', 'PIShield-style probe'), ('pis_win', 'PIShield-style, windowed'), ('meanpool_doc', 'Mean-pool probe (doc.\\ labels)'), ('meanpool_tok', 'Mean of token logits'),
    ('piguard', 'PIGuard'), ('protectai', 'ProtectAI v2'), ('bge', 'BGE + LR'), ('ppl_w16', 'Perplexity (window)'), ('ppl_mean', 'Perplexity (mean)'), ('kad', 'Known-answer'),
    ('datasentinel', 'DataSentinel')]] + [None, ('tv', 'TriView'), ('tvt', 'TriView+T'), ('atpistt', 'AT + PIShield-style + TaskTracker'), ('nospan3', 'AT + PIShield-style + PIShield win.'), ('all3', 'DeBERTa cls.\\ + AT + PIShield-style')]
c7_table(C7ALL, 'tab:s_c7', 'Final confirmation: all scored baselines and explored monitors (single run; $^\\dagger$: scored after the confirmation). Columns as in Table 2 of the paper.', 'supplementary/tab_s_c7.tex')
out = ['\\begin{table}[!tb]', '\\centering',
       '\\caption{Pre-specified primary hypotheses \\methodTT\\ $>$ comparator in macro TPR@1\\% on the fresh sources: $\\Delta$, 95\\% paired bootstrap CI, Holm-adjusted one-sided $p$ (holds if $p\\le0.025$). Right: pre-specified secondary worst-source comparison. B$^*$: best single baseline on development data.}',
       '\\label{tab:c7h}', '\\footnotesize', '\\setlength{\\tabcolsep}{3.5pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}llccccc@{}}', '\\toprule',
       ' & & \\multicolumn{4}{c}{Macro TPR@1\\% (primary)} & Worst source \\\\', '\\cmidrule(lr){3-6}\\cmidrule(l){7-7}',
       ' & Comparator & $\\Delta$ & 95\\% CI & $p_{\\mathrm{Holm}}$ & Holds & $\\Delta$ [95\\% CI] \\\\', '\\midrule']
for h, name, t in [('p1', 'Attention Tracker (B$^*$)', 'bstar'), ('p2', 'PIShield-style probe', 'pisx'), ('p3', 'TriView', 'tv')]:
    out.append(f'H{h[1]} & {name} & \\rescell{{c7_{h}_diff}} & \\rescell{{c7_{h}_ci}} & \\rescell{{c7_{h}_pholm}} & \\rescell{{c7_{h}_holds}} & \\rescell{{c7_d_worst_{t}}} \\rescell{{c7_ci_worst_{t}}} \\\\')
out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
(ROOT / 'supplementary/tab_s_c7h.tex').write_text('\n'.join(out).replace('[!tb]', '[h]') + '\n')
# calibrated operating points on the fresh data (conformal threshold from n=100 clean outputs per source)
out = ['\\begin{table}[!tb]', '\\centering',
       '\\caption{Calibrated operating points on the fresh sources: threshold at the maximum score of 100 clean inputs of the source (bound 1/101), 200 draws per source. FPR: mean realized FPR (macro); P95: 95th percentile of realized FPR, worst source; TPR: macro.}',
       '\\label{tab:c7cal}', '\\footnotesize', '\\begin{tabular}{@{}lccc@{}}', '\\toprule', 'Monitor & FPR & P95 & TPR \\\\', '\\midrule']
for t, name in [('tw', '\\methodTT'), ('bstar', 'Attention Tracker'), ('pisx', 'PIShield-style probe'), ('tv', 'TriView')]:
    out.append(f'{name} & \\rescell{{c7cal_fpr_{t}}} & \\rescell{{c7cal_p95_{t}}} & \\rescell{{c7cal_tpr_{t}}} \\\\')
out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(ROOT / 'supplementary/tab_s_c7cal.tex').write_text('\n'.join(out).replace('[!tb]', '[h]') + '\n')

# POST HOC: per-source differences with item-bootstrap CIs on the fresh sources (supplement)
out = ['\\begin{table}[h]', '\\centering',
       '\\caption{Final confirmation, per source$^\\dagger$: difference in TPR@1\\% between \\methodTT\\ and each comparator, with a stratified item-bootstrap 95\\% CI within the source (2000 resamples). Win/loss: CI above/below zero.}',
       '\\label{tab:s_src}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.5pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lcccccc@{}}', '\\toprule',
       'Comparator & ' + ' & '.join(S7N) + ' \\\\', '\\midrule']
for tg, name in [('bstar', 'Attention Tracker'), ('pisx', 'PIShield-style probe'), ('tv', 'TriView'), ('atpistt', 'AT + PIShield-style + TaskTracker')]:
    out.append(f'{name} & ' + ' & '.join(f'\\rescell{{src_d_{g}_{tg}}} \\rescell{{src_ci_{g}_{tg}}}' for g in S7) + ' \\\\')
out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
(ROOT / 'supplementary/tab_s_src.tex').write_text('\n'.join(out) + '\n')
# per-source table in the main paper, transposed (sources as rows)
out = ['\\begin{table}[!tb]', '\\centering',
       '\\caption{Per-source difference in TPR@1\\% between \\methodTT\\ and each comparator on the fresh sources, with a stratified item-bootstrap 95\\% CI within the source$^\\dagger$.}',
       '\\label{tab:src}', '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lcccc@{}}', '\\toprule',
       'Source & vs Attention Tracker & vs PIShield-style & vs TriView & vs AT+PIS+TT \\\\', '\\midrule']
for g, gn in zip(S7, ['SEP', 'OPI', 'LLMail-Inject', 'SPML', 'deepset', 'SafeGuard']):
    out.append(f'{gn} & ' + ' & '.join(f'\\rescell{{src_d_{g}_{tg}}} \\rescell{{src_ci_{g}_{tg}}}' for tg in ['bstar', 'pisx', 'tv', 'atpistt']) + ' \\\\')
out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
out[-2] = '\\end{tabular}}'
(ROOT / 'manuscript/tab_src.tex').write_text('\n'.join(out) + '\n')
