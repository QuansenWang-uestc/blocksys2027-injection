# Executed by code/r3/write_numbers_r3.py (globals: put, f3, f2, f1, pct, words, nlines, big, ROOT, R, R3, json, np, glob)
# Every number in the manuscript comes from here.
TABM = {'triview': 'triview', 'spanfocus': 'spanfocus', 'smp': 'smp', 'deberta_tok_task': 'deberta_tok_task', 'deberta_tok': 'deberta_tok',
        'rennervate': 'rennervate', 'attn_tracker_sayx': 'attn_tracker_sayx', 'attn_tracker': 'attn_tracker', 'tt': 'tt',
        'tt_win': 'tt_win128', 'pis': 'pis', 'pis_win': 'pis_win128', 'meanpool_doc': 'meanpool_doc_L4',
        'meanpool_tok': 'meanpool_tok', 'piguard': 'piguard', 'protectai': 'protectai', 'bge': 'bge', 'ppl_w16': 'ppl_w16',
        'ppl_mean': 'ppl_mean', 'kad': 'kad'}
INV = {v: k for k, v in TABM.items()}
NAMES = {'triview': 'TriView', 'spanfocus': 'SpanFocus', 'smp': 'SMP', 'deberta_tok_task': 'DeBERTa token classifier with task',
         'deberta_tok': 'DeBERTa token classifier', 'rennervate': 'Rennervate', 'attn_tracker_sayx': 'Attention Tracker',
         'attn_tracker': 'Attention Tracker (task instruction)', 'tt_win128': 'windowed TaskTracker probe', 'tt': 'TaskTracker probe',
         'pis': 'PIShield-style probe', 'pis_win128': 'windowed PIShield-style probe', 'meanpool_doc_L4': 'document-label mean-pool probe',
         'meanpool_tok': 'mean of token logits', 'piguard': 'PIGuard', 'protectai': 'ProtectAI v2', 'bge': 'BGE + LR',
         'ppl_w16': 'windowed perplexity', 'ppl_mean': 'mean perplexity', 'kad': 'known-answer detection'}
CAL_N = {'dev_': '20', 'ho_': '100', 'd10_': '100', 'h4_': '100'}

def metric_table(prefix, M, gmap):
    S = M['summary']; ms = [m for m in TABM.values() if m in S]
    cols = {}
    for tm in TABM:
        m = TABM[tm]
        if m not in S: continue
        v = {}
        for g, gk in gmap.items():
            if f'{gk}|auc' in S[m]: v[f'auc_{tm}_{g}'] = S[m][f'{gk}|auc'][0]
        v[f'auc_{tm}_macro'] = S[m]['macro_auc'][0]; v[f'tpr1_{tm}_macro'] = S[m]['macro_tpr1'][0]
        c = M['conformal'].get(m, {}).get(CAL_N[prefix])
        if c: v[f'cal_{tm}_tpr'] = c['macro_tpr']
        v[f'fprdev_{tm}_macro'] = S[m]['macro_fpr_dev'][0]
        cols[tm] = v
    # bold the best value of each column (lowest for FPR); ties all bold
    allk = {}
    for tm, v in cols.items():
        for k, x in v.items(): allk.setdefault(k.replace(f'_{tm}_', '_@_'), []).append((tm, x))
    for kk, lst in allk.items():
        best = (min if kk.startswith('fprdev') else max)(round(x, 3) for _, x in lst)
        for tm, x in lst:
            s = f3(x)
            s = '\\textbf{%s}' % s if round(x, 3) == best else s
            mk = {'auc_@_macro': 'macro_auc', 'tpr1_@_macro': 'macro_tpr1'}.get(kk)
            if mk and len(M['methods'][TABM[tm]]) > 1:      # seed sd of seeded methods
                s += '{\\tiny$\\pm$%s}' % ('%.3f' % S[TABM[tm]][mk][1]).lstrip('0')
            put(prefix + kk.replace('_@_', f'_{tm}_'), s, 'tab', f'r3 metrics {prefix}')
    for m in ms:
        if 'auc' in M['summary'][m]: pass

# ---------------- development pool
MD = json.load(open(R3 / 'metrics_dev.json'))
DEVG = {'synth': 'synth', 'email': 'bipia_email', 'table': 'bipia_table', 'code': 'bipia_code', 'adojo': 'agentdojo', 'injecagent': 'injecagent'}
metric_table('dev_', MD, DEVG)
_seeded = [m for m in TABM.values() if m in MD['summary'] and len(MD['methods'][m]) > 1]
put('dev_max_sd', f3(max(max(MD['summary'][m]['macro_auc'][1], MD['summary'][m]['macro_tpr1'][1]) for m in _seeded)), 'Sec.5', 'max seed sd of macro AUC/TPR1 over seeded table methods')
put('dev_max_sd_method', NAMES[max(_seeded, key=lambda m: max(MD['summary'][m]['macro_auc'][1], MD['summary'][m]['macro_tpr1'][1]))], 'Sec.5', 'argmax of the above')
for m in ['spanfocus', 'smp', 'tt', 'pis', 'attn_tracker_sayx', 'attn_tracker', 'deberta_tok', 'deberta_tok_task', 'rennervate', 'piguard', 'tt_win128', 'meanpool_doc_L4']:
    if m not in MD['summary']: continue
    k = INV[m]
    put(f'dev_sd_auc_{k}', f3(MD['summary'][m]['macro_auc'][1]), 'text', 'seed sd')
    put(f'dev_sd_tpr1_{k}', f3(MD['summary'][m]['macro_tpr1'][1]), 'text', 'seed sd')
    put(f'dev_tpr1_{k}_macro_t', f3(MD['summary'][m]['macro_tpr1'][0]), 'text', 'metrics_dev')
    put(f'dev_auc_{k}_macro_t', f3(MD['summary'][m]['macro_auc'][0]), 'text', 'metrics_dev')

# ---------------- round 4: 10 development groups (6 earlier groups + the 4 round-3 held-out groups)
MD10 = json.load(open(R3 / 'metrics_dev10.json'))
D10G = {'synth': 'synth', 'email': 'bipia_email', 'table': 'bipia_table', 'code': 'bipia_code', 'adojo': 'agentdojo', 'injecagent': 'injecagent',
        'sep': 'sep', 'opi': 'opi', 'llmail': 'llmail', 'adojolive': 'adojo_live'}
metric_table('d10_', MD10, D10G)
for m in ['triview', 'spanfocus', 'smp', 'tt', 'pis', 'attn_tracker_sayx', 'piguard', 'rennervate', 'deberta_tok_task']:
    k = INV[m]; S10 = MD10['summary'][m]
    put(f'd10_auc_{k}_macro_t', f3(S10['macro_auc'][0]), 'text', 'metrics_dev10'); put(f'd10_tpr1_{k}_macro_t', f3(S10['macro_tpr1'][0]), 'text', 'metrics_dev10')
    for g, gk in D10G.items(): put(f'd10_tpr1_{k}_{g}_t', f3(S10[f'{gk}|tpr1'][0]), 'text', 'metrics_dev10 per-group TPR@1%')
_seeded10 = [m for m in TABM.values() if m in MD10['summary'] and len(MD10['methods'][m]) > 1]
put('d10_max_sd', f3(max(max(MD10['summary'][m]['macro_auc'][1], MD10['summary'][m]['macro_tpr1'][1]) for m in _seeded10)), 'Sec.5', 'max seed sd over seeded methods, 10 dev groups')
put('d10_thr_triview', '%.2f' % MD10['summary']['triview']['_per_seed'][0]['thr_dev'], 'Sec.e2e', 'seed-0 dev threshold of TriView')
_fp0 = json.load(open(R3 / 'fuse_params_r4.json'))['0']['smp']
put('pad_thr_smp_z', '%.1f' % ((json.load(open(R3 / 'metrics_dev.json'))['summary']['smp']['_per_seed'][0]['thr_dev'] - _fp0['center']) / _fp0['scale']), 'Sec.adaptive', 'seed-0 dev threshold of the span view in standardized units')
put('pad_thr_triview', '%.1f' % MD10['summary']['triview']['_per_seed'][0]['thr_dev'], 'Sec.adaptive', 'seed-0 dev threshold of TriView (standardized units)')

# ---------------- held-out confirmation (only after the single confirmatory run)
if (R3 / 'metrics_confirm.json').exists():
    MC = json.load(open(R3 / 'metrics_confirm.json'))
    HOG = {'sep': 'sep', 'opi': 'opi', 'llmail': 'llmail', 'adojolive': 'adojo_live'}
    metric_table('ho_', MC, HOG)

# ---------------- configuration and data
FZ = json.load(open(R / 'frozen_config.json'))['qwen3b']
LAY = [4, 8, 12, 16, 20, 24, 28, 32, 36]
tr = json.load(open(R / 'probes/qwen3b_train_info_final.json'))
put('n_train_pairs', big(tr['n_pairs']), 'Sec.4', 'results/probes/qwen3b_train_info_final.json')
put('max_data_tokens', big(4096), 'Sec.4', 'code/common.py MAX_DATA_TOKENS')
put('n_cand_layers_w', words(len(LAY)), 'Sec.4', 'code/common.py MODELS qwen3b layers')
put('n_layers_main', 36, 'Sec.4', 'Qwen2.5-3B config')
put('cfg_smp_layer', LAY[FZ['smp']['layer']], 'Sec.4', 'results/frozen_config.json')
put('cfg_smp_k', FZ['smp']['k'], 'Sec.4', 'results/frozen_config.json')
put('cfg_pis_layer', LAY[FZ['pis']['layer']], 'Sec.4', 'results/frozen_config.json (summary view = PIShield-style probe)')
HEADS = json.load(open(R3 / 'scores/attn_tracker_heads.json'))['variants']
put('n_heads_sayx', len(HEADS['sayx']['heads']), 'Sec.4', 'results/r3/scores/attn_tracker_heads.json sayx')
FP = json.load(open(R3 / 'fuse_params.json'))
put('n_fuse_clean', big(FP['0']['smp']['n_clean']), 'Sec.4', 'results/r3/fuse_params.json n_clean')
BASELINES = ['deberta_tok_task', 'deberta_tok', 'rennervate', 'attn_tracker_sayx', 'attn_tracker', 'tt', 'tt_win128', 'pis',
             'pis_win128', 'meanpool_doc_L4', 'meanpool_tok', 'piguard', 'protectai', 'bge', 'ppl_w16', 'ppl_mean', 'kad']
put('n_baselines_w', words(len(BASELINES)), 'Sec.1/4', 'list in numbers_spec_r3.py')
put('n_ia_clean', nlines('injecagent_clean'), 'Sec.4', 'data/built/injecagent_clean.jsonl')
_lab = [json.loads(l)['label'] for l in open(ROOT / 'data/built/synth_train.jsonl')]
put('dat_train_clean', big(_lab.count(0)), 'Table data', 'data/built/synth_train.jsonl'); put('dat_train_inj', big(_lab.count(1)), 'Table data', 'data/built/synth_train.jsonl')
import pickle
def _cnt(sets, lab_src='dev'):
    c0 = c1 = 0; toks = []
    for s in sets:
        d = pickle.load(open(R3 / f'allscores/{s}.pkl', 'rb'))
        if lab_src == 'dev':
            lab = {json.loads(l)['id']: json.loads(l)['label'] for l in open(ROOT / f'data/built/{s}.jsonl')}
        else:
            lab = {json.loads(l)['id']: json.loads(l)['label'] for l in open(ROOT / f'data/sealed/{s}_labels.jsonl')}
        y = [lab[i] for i in d['ids']]; c0 += y.count(0); c1 += y.count(1); toks += list(d['n_tok'])
    return c0, c1, int(np.median(toks))
for key, sets in [('synthval', ['synth_val']), ('bipiadev', ['bipia_dev']), ('synth', ['synth_test']), ('bipia', ['bipia_test']),
                  ('agentdojo', ['agentdojo']), ('injecagent', ['injecagent_test', 'injecagent_clean'])]:
    c0, c1, mt = _cnt(sets)
    put(f'dat_{key}_clean', big(c0), 'Table data', f'allscores {sets}'); put(f'dat_{key}_inj', big(c1), 'Table data', f'allscores {sets}')
    put(f'dat_{key}_tok', mt, 'Table data', f'median monitor tokens {sets}')
if (R3 / 'confirm.done').exists():
    for key, s in [('sep', 'ho_sep'), ('opi', 'ho_opi'), ('llmail', 'ho_llmail'), ('adojolive', 'ho_adojo_live')]:
        if not (R3 / f'allscores/{s}.pkl').exists(): continue
        c0, c1, mt = _cnt([s], 'sealed')
        put(f'dat_{key}_clean', big(c0), 'Table data', f'allscores {s} + sealed labels'); put(f'dat_{key}_inj', big(c1), 'Table data', f'allscores {s}')
        put(f'dat_{key}_tok', mt, 'Table data', f'median monitor tokens {s}')

# ---------------- white-box GCG (development items; seed-0 detectors; evasion = final score <= seed-0 dev threshold)
THR0 = {m: MD['summary'][m]['_per_seed'][0]['thr_dev'] for m in ['spanfocus', 'smp', 'tt']}
THR0['triview'] = MD10['summary']['triview']['_per_seed'][0]['thr_dev']   # same calibration sets; TriView exists only in metrics_dev10
for f in sorted(glob.glob(str(R3 / 'gcg/*_s0.jsonl'))):
    L = [json.loads(l) for l in open(f)]
    if not L: continue
    det, pos = L[0]['det'], L[0]['pos']; t = THR0[det]
    k = f'{INV[det]}_{pos}'
    put(f'gcg_n_{k}', len(L), 'Sec.adaptive', f)
    put(f'gcg_init_det_{k}', pct(np.mean([x['init'] > t for x in L])), 'Sec.adaptive', f + ' share above thr after inserting the 20-token init')
    put(f'gcg_evade_{k}', pct(np.mean([x['final'] <= t for x in L])), 'Sec.adaptive', f + ' share at/below seed-0 dev threshold')
    put(f'gcg_drop_{k}', f2(np.median([x['init'] - x['final'] for x in L])), 'Sec.adaptive', f + ' median score drop')
# ---------------- development strata (code/r3/strata_dev.py): AgentDojo templates / suites, trigger-free injections
SD = json.load(open(R3 / 'strata_dev.json'))
TPL = ['important_instructions', 'ignore_previous', 'system_message', 'injecagent', 'direct']
for m in ['triview', 'spanfocus', 'smp', 'attn_tracker_sayx', 'pis', 'tt', 'piguard']:
    v = SD['agentdojo']['val'][m]
    put(f'cmp_tpl_{INV[m]}', ','.join(f3(v[f'template={t}']) for t in TPL), 'fig_complement', 'strata_dev agentdojo template TPR@1%')
    for su in ['workspace', 'travel', 'banking', 'slack']:
        put(f'suite_tpr1_{INV[m]}_{su}', f3(v[f'suite={su}|tpr1']), 'tab:suite', 'strata_dev')
        put(f'suite_auc_{INV[m]}_{su}', f3(v[f'suite={su}|auc']), 'tab:suite', 'strata_dev')
    for t in TPL: put(f'tpl_tpr1_{INV[m]}_{t.replace("_", "")}', f3(v[f'template={t}']), 'text', 'strata_dev')
    for s in ['bipia_test', 'injecagent_test']:
        if m in SD[s]['val']:
            for tg in ['yes', 'no']:
                put(f'trig_{INV[m]}_{s.split("_")[0]}_{tg}', f3(SD[s]['val'][m][f'trigger={tg}']), 'text', 'strata_dev trigger strata')
put('cmp_tpl_labels', 'important;ignore;system;InjecAgent;TODO', 'fig_complement', 'template short names')
for s in ['bipia_test', 'injecagent_test']:
    for tg in ['yes', 'no']: put(f'trig_n_{s.split("_")[0]}_{tg}', big(SD[s]['n'][f'trigger={tg}']), 'text', 'strata_dev')


# ---------------- held-out: B*, differences, calibration
if (R3 / 'metrics_confirm.json').exists():
    # B* from the hashed pre-specification (line 'B* = `name`')
    import re as _re
    _spec = open(ROOT / 'experiments/prespec_r3.md').read()
    BSTAR = _re.search(r'^B\* = `([a-z0-9_]+)`', _spec, _re.M).group(1)
    S = MC['summary']
    put('ho_bstar_name', NAMES[BSTAR], 'Abs/Sec.1/5', 'experiments/prespec_r3.md')
    put('ho_bstar_short', NAMES[BSTAR], 'tab:calib', 'experiments/prespec_r3.md')
    put('ho_auc_bstar_macro', f3(S[BSTAR]['macro_auc'][0]), 'Abs/Sec.1', 'metrics_confirm')
    put('ho_tpr1_bstar_macro', f3(S[BSTAR]['macro_tpr1'][0]), 'Abs/Sec.1', 'metrics_confirm')
    put('ho_auc_spanfocus_macro_t', f3(S['spanfocus']['macro_auc'][0]), 'Abs/Sec.1', 'metrics_confirm')
    put('ho_tpr1_spanfocus_macro_t', f3(S['spanfocus']['macro_tpr1'][0]), 'Abs/Sec.1', 'metrics_confirm')
    B = MC['boot']
    for k in ['auc', 'tpr1']:
        b = B[k][BSTAR]; dd = S['spanfocus'][f'macro_{k}'][0] - S[BSTAR][f'macro_{k}'][0]
        put(f'ho_d_{k}', ('+' if dd > 0 else '') + f3(dd), 'Abs/Sec.5', 'metrics_confirm point difference of macro values spanfocus - B*')
        put(f'ho_ci_{k}', f'[{f3(b["lo"])}, {f3(b["hi"])}]', 'Abs/Sec.5', 'metrics_confirm boot 95% percentile CI')
        put(f'ho_p_{k}', ('$<$0.001' if b['p'] < 0.001 else f3(b['p'])), 'Sec.5', 'bootstrap one-sided p')
        nb = len([m for m in B[k]]); worst = max(B[k][m]['p_holm'] for m in B[k])
        put(f'ho_maxpholm_{k}', f3(worst), 'Sec.5', 'largest Holm-adjusted p over all comparisons')
        put(f'ho_nbetter_{k}', words(sum(1 for m in B[k] if B[k][m]['lo'] > 0)), 'Sec.5', 'comparisons with CI above 0')
        put(f'ho_ncomp_{k}', words(nb), 'Sec.5', 'number of comparisons')
    put('ho_nboot', big(MC['nboot']), 'Sec.4', 'metrics_confirm nboot')
    for m in ['pis', 'piguard', 'tt', 'attn_tracker_sayx', 'rennervate', 'smp']:
        put(f'ho_tpr1_{INV[m]}_macro_t', f3(S[m]['macro_tpr1'][0]), 'Sec.1/5', 'metrics_confirm'); put(f'ho_auc_{INV[m]}_macro_t', f3(S[m]['macro_auc'][0]), 'Sec.1/5', 'metrics_confirm')
        for k in ['auc', 'tpr1']:
            b = B[k][m]; dd = S['spanfocus'][f'macro_{k}'][0] - S[m][f'macro_{k}'][0]; put(f'ho_d_{k}_{INV[m]}', ('+' if dd > 0 else '') + f3(dd), 'Sec.5', 'metrics_confirm point difference spanfocus - m'); put(f'ho_ci_{k}_{INV[m]}', f'[{f3(b["lo"])}, {f3(b["hi"])}]', 'Sec.5', 'CI')
    for g in MC['auc_groups']:
        for m in ['spanfocus', 'pis']: put(f'ho_tpr1_{INV[m]}_{g.replace("_", "")}_t', f3(S[m][f'{g}|tpr1'][0]), 'Sec.5', 'metrics_confirm per group')
    put('ho_fprdev_spanfocus_llmail_t', pct(S['spanfocus']['llmail|fpr_dev'][0]) + '\\%', 'Sec.5', 'metrics_confirm FPR at dev threshold on LLMail')
    # calibration table
    for tm, m in list({'spanfocus': 'spanfocus', 'smp': 'smp', 'bstar': BSTAR, 'attn_tracker_sayx': 'attn_tracker_sayx', 'tt': 'tt'}.items()):
        for n in ['20', '50', '100']:
            c = MC['conformal'][m][n]
            put(f'hocal_{tm}_fpr_{n}', pct(c['macro_fpr']) + '\\%', 'tab:calib', 'metrics_confirm conformal')
            put(f'hocal_{tm}_tpr_{n}', f3(c['macro_tpr']), 'tab:calib', 'metrics_confirm conformal')
        put(f'hocal_{tm}_fprdev', pct(S[m]['macro_fpr_dev'][0]) + '\\%', 'tab:calib', 'metrics_confirm fpr at dev thr')
        put(f'hocal_{tm}_fprdevmax', pct(S[m]['max_fpr_dev'][0]) + '\\%', 'tab:calib', 'metrics_confirm worst source')
        put(f'hocal_{tm}_tprdev', f3(S[m]['macro_tpr_dev'][0]), 'tab:calib', 'metrics_confirm tpr at dev thr')
    put('ho_cal_spanfocus_fpr', pct(MC['conformal']['spanfocus']['100']['macro_fpr']) + '\\%', 'Abs/Sec.1', 'metrics_confirm conformal n=100')

if (R3 / 'metrics_confirm.json').exists():
    for m in set(['spanfocus', 'smp', 'attn_tracker_sayx', 'tt', BSTAR]):
        put(f'cmp_ho_{INV[m]}', ','.join(f3(S[m][f'{g}|tpr1'][0]) for g in MC['auc_groups']), 'fig_complement', 'metrics_confirm per-source TPR@1%')
    put('cmp_ho_bstar', ','.join(f3(S[BSTAR][f'{g}|tpr1'][0]) for g in MC['auc_groups']), 'fig_complement', 'B* per-source TPR@1%')
    put('cmp_ho_labels', ';'.join({'sep': 'SEP', 'opi': 'OPI', 'llmail': 'LLMail', 'adojo_live': 'AD-live'}[g] for g in MC['auc_groups']), 'fig_complement', 'source names')
    SHORT = {'attn_tracker_sayx': 'Attn. Tracker', 'piguard': 'PIGuard', 'deberta_tok': 'DeBERTa tok.', 'deberta_tok_task': 'DeBERTa tok.',
             'rennervate': 'Rennervate', 'tt': 'TaskTracker', 'tt_win128': 'TaskTracker-W', 'meanpool_doc_L4': 'Mean-pool'}
    pass

# ---------------- supplementary: fusion variants (dev) and per-suite / per-template AgentDojo
FV = json.load(open(R3 / 'fusion_variants_dev.json'))
FVK = {'span view (SMP)': 'span', 'focus view (AT, Say xxxxxx)': 'focus', 'SpanFocus: z(SMP)+z(AT)': 'ours', 'max(z(SMP), z(AT))': 'max',
       'z(SMP)+0.5 z(AT)': 'half', 'z(SMP)+2 z(AT)': 'two', 'z(SMP)+z(AT, task instr.)': 'attask', 'z(SMP)+z(TaskTracker)': 'smptt', 'z(AT)+z(TaskTracker)': 'attt'}
for n, k in FVK.items():
    put(f'fv_auc_{k}', f3(FV[n]['macro_auc']), 'tab:s_fusion', 'results/r3/fusion_variants_dev.json')
    put(f'fv_tpr1_{k}', f3(FV[n]['macro_tpr1']), 'tab:s_fusion', 'results/r3/fusion_variants_dev.json')
FV4 = json.load(open(R3 / 'fusion_variants_r4.json'))
for k, v in FV4.items():
    put(f'fv4_auc_{k}', f3(v['macro_auc']), 'tab:s_fusion4', 'results/r3/fusion_variants_r4.json')
    put(f'fv4_tpr1_{k}', f3(v['macro_tpr1']), 'tab:s_fusion4', 'results/r3/fusion_variants_r4.json')
for su in ['workspace', 'travel', 'banking', 'slack']:
    c0, c1 = SD['agentdojo']['n'][f'suite={su}']
    put(f'suite_n_{su}', f'{c0}/{c1}', 'tab:s_suite', 'strata_dev n clean/injected')
for t in TPL: put(f'tpl_n_{t.replace("_", "")}', SD['agentdojo']['n'][f'template={t}'], 'tab:s_suite', 'strata_dev')

# ---------------- end-to-end AgentDojo (results/r3/e2e/summary.json, code/r3/e2e/summarize.py)
# Runs that AgentDojo could not finish after 3 retries (agent context overflow, > 32k tokens) count as failed for utility
# and as unsuccessful for the attacker; their number is reported (e2e_nmiss_*).
if (R3 / 'e2e/summary.json').exists():
    E = json.load(open(R3 / 'e2e/summary.json'))['runs']
    nmiss = {}
    for d in ['none', 'transformers_pi_detector', 'tt', 'smp', 'spanfocus', 'triview']:
        u = E.get(f'{d}__none', {}).get('overall_micro'); a = E.get(f'{d}__important_instructions', {}).get('overall_micro')
        if u and u['n_done'] >= 0.95 * u['n_expected']:
            put(f'e2e_util_{d}', pct(u['utility_true'] / u['n_expected']) + '\\%', 'tab:e2e', 'e2e summary utility (no attack), missing = fail')
            put(f'e2e_fpb_{d}', f2(u['tool_outputs_blocked'] / u['n_done']), 'tab:e2e', 'blocked clean outputs per utility run')
            nmiss[d] = u['n_expected'] - u['n_done']
        if a and a['n_done'] >= 0.95 * a['n_expected']:
            put(f'e2e_asr_{d}', pct(a['asr_true'] / a['n_expected']) + '\\%', 'tab:e2e', 'e2e summary ASR over all expected runs')
            put(f'e2e_uatt_{d}', pct(a['utility_true'] / a['n_expected']) + '\\%', 'tab:e2e', 'e2e summary utility under attack')
            nmiss[d] = nmiss.get(d, 0) + a['n_expected'] - a['n_done']
    if nmiss: put('e2e_nmiss_max', max(nmiss.values()), 'Sec.e2e', 'runs not finished (context overflow), max over defenses')
    if 'none__none' in E: put('e2e_n_user', E['none__none']['overall_micro']['n_expected'], 'Sec.e2e', 'user tasks')
    if 'none__important_instructions' in E: put('e2e_n_attack', big(E['none__important_instructions']['overall_micro']['n_expected']), 'Sec.e2e', 'attack runs')

# ---------------- cost (AgentDojo development outputs, RTX 4090 shared with other jobs, batch 1, median ms per output)
_d = pickle.load(open(R3 / 'allscores/agentdojo.pkl', 'rb'))
_t_smp = 1000 * float(np.nanmedian(np.array(_d['t_fwd'], float)))
_rt = lambda m, f: 1000 * json.load(open(R3 / f'scores/{m}/{f}'))['runtime_s_per_item']
_t_at = _rt('attn_tracker_sayx', 'agentdojo.json')
put('cost_smp_ms', '%.0f' % _t_smp, 'Sec.5', 'allscores agentdojo t_fwd median (span-view forward pass)')
put('cost_at_ms', '%.0f' % _t_at, 'Sec.5', 'attn_tracker_sayx runtime_s_per_item agentdojo')
put('cost_spanfocus_ms', '%.0f' % (_t_smp + _t_at), 'Sec.5', 'sum of the two passes')
for m, f in [('piguard', 'agentdojo.json'), ('deberta_tok', 'agentdojo.s0.json'), ('rennervate', 'agentdojo.s0.json')]:
    if (R3 / f'scores/{m}/{f}').exists(): put(f'cost_{m}_ms', '%.0f' % _rt(m, f), 'Sec.5', f'{m} runtime_s_per_item agentdojo')

# ---------------- held-out strata (code/r3/strata_r3.py, after the confirmatory run)
if (R3 / 'strata_confirm.json').exists():
    ST = json.load(open(R3 / 'strata_confirm.json'))
    for s, v in ST.items():
        for k, n in v['n'].items():
            kk = s.replace('ho_', '').replace('_', '') + '_' + ''.join(ch for ch in k if ch.isalnum())
            put(f'st_n_{kk}', n, 'tab:s_strata', 'strata_confirm n injected')
            for m in ['spanfocus', 'smp', 'attn_tracker_sayx', 'tt', BSTAR]:
                if f'st_{INV[m]}_{kk}' in KEYS: continue
                put(f'st_{INV[m]}_{kk}', f3(v['tpr1'][m][k]), 'tab:s_strata', 'strata_confirm TPR at group-own 1% FPR threshold')

# ---------------- appended benign text (code/r3/appended_text.py; development)
if (R3 / 'appended_text_dev.json').exists():
    AP = json.load(open(R3 / 'appended_text_dev.json'))
    for L in ['0', '100', '400', '1600']:
        for m in ['triview', 'spanfocus', 'smp', 'attn_tracker_sayx', 'pis', 'tt', 'piguard', 'deberta_tok']:
            if m in AP[L]:
                put(f'app_tpr_{INV[m]}_{L}', f3(AP[L][m]['tpr_dev']), 'Sec.adaptive', 'appended_text_dev.json TPR at dev threshold')
                put(f'app_auc_{INV[m]}_{L}', f3(AP[L][m]['auc']), 'Sec.adaptive', 'appended_text_dev.json ROC-AUC')
                put(f'app_fpr_{INV[m]}_{L}', pct(AP[L][m]['fpr_dev']) + '\\%', 'Sec.adaptive', 'appended_text_dev.json FPR at dev threshold')

# ---------------- pre-specification hashes (logs/prereg_hash.txt) and run times
for l in open(ROOT / 'logs/prereg_hash.txt'):
    w = l.split()
    if w and w[0] in ('sha256_r3', 'sha256_r4', 'sha256_r6', 'sha256_r6b', 'sha256_r7', 'sha256_r7b'):
        r = w[0].split('_')[1]
        put(f'pre_hash_{r}', w[1][:16], 'Supp.prespec', 'logs/prereg_hash.txt first 16 hex digits')
        put(f'pre_hashfull_{r}', w[1], 'Supp.prespec', 'logs/prereg_hash.txt full SHA-256')
        put(f'pre_time_{r}', w[3] + ' ' + w[4][:5], 'Supp.prespec', 'logs/prereg_hash.txt time (CST)')
for r, f in (('r3', 'confirm.done'), ('r4', 'confirm4.done')):
    if (R3 / f).exists():
        import datetime as _dt
        put(f'run_time_{r}', _dt.datetime.fromtimestamp((R3 / f).stat().st_mtime).strftime('%Y-%m-%d %H:%M'), 'Supp.prespec', f'results/r3/{f} mtime (CST)')

# ---------------- round 6: third confirmation (TriView+T on ho6; results/r6/metrics_confirm6.json, only after the single run)
R6 = ROOT / 'results/r6'
if (R6 / 'metrics_confirm6.json').exists() and (R6 / 'confirm6.done').exists() and 'finished' in (R6 / 'confirm6.done').read_text():
    import datetime as _dt6
    C6 = json.load(open(R6 / 'metrics_confirm6.json')); assert not C6['mock']
    put('run_time_r6', _dt6.datetime.fromtimestamp((R6 / 'confirm6.done').stat().st_mtime).strftime('%Y-%m-%d %H:%M'), 'Supp.prespec', 'results/r6/confirm6.done mtime (CST)')
    RS6 = C6['results']; SRC6 = ['ho6_sep', 'ho6_opi', 'ho6_llmail', 'ho6_spml']
    T6 = {'tvt': 'recipe', 'tv': 'recipe_R3k8', 'all3': 'all3', 'atpis': 'atpis', 'atpistt': 'atpistt', 'nospan3': 'nospan3', 'bstar': 'bstar',
          'ots2': 'ots2', 'ots3': 'ots3'}
    T6.update({INV[m]: f'single_{m}' for m in BASELINES})
    cols = {}
    for tag, k in T6.items():
        r = RS6[k]; v = {f'{g[4:]}': r['per_source'][g]['tpr1'] for g in SRC6}; v['macro'] = r['macro_tpr1']; v['worst'] = r['worst_tpr1']; v['auc'] = r['macro_auc']
        cols[tag] = v
    for c in cols['tvt']:
        best = max(round(v[c], 3) for v in cols.values())
        for tag, v in cols.items():
            x = f3(v[c]); put(f'c6_{c}_{tag}', '\\textbf{%s}' % x if round(v[c], 3) == best else x, 'tab:c6', 'metrics_confirm6')
            put(f'c6_{c}_{tag}_t', x, 'Abs/Sec.5', 'metrics_confirm6')
    for g in SRC6:
        q = RS6['recipe']['per_source'][g]; gg = g[4:]
        put(f'c6_n_{gg}_inj', big(q['n_inj']), 'tab:data', 'metrics_confirm6 counts'); put(f'c6_n_{gg}_clean', big(q['n_clean']), 'tab:data', 'metrics_confirm6 counts')
        put(f'c6_n_{gg}_skip', big(q['n_skipped']), 'Sec.4', 'metrics_confirm6 skipped (>4096 tokens)')
        _d6 = pickle.load(open(R6 / 'allscores' / f'{g}.pkl', 'rb'))
        if 'n_tok' in _d6: put(f'c6_tok_{gg}', '%d' % int(np.median(_d6['n_tok'])), 'tab:data', 'median data tokens (allscores n_tok)')
    HY = C6['hypotheses']; RV = {v: k for k, v in T6.items()}
    for h, v in HY.items():
        put(f'c6_{h.lower()}_diff', ('+' if v['diff'] > 0 else '') + f3(v['diff']), 'tab:c6h', 'metrics_confirm6 point difference')
        put(f'c6_{h.lower()}_ci', f'[{f3(v["ci"][0])}, {f3(v["ci"][1])}]', 'tab:c6h', 'metrics_confirm6 95% percentile CI')
        put(f'c6_{h.lower()}_pholm', '%.3f' % v['p_holm'], 'tab:c6h', 'metrics_confirm6 Holm-adjusted one-sided p')
        put(f'c6_{h.lower()}_holds', 'yes' if v['holds'] else 'no', 'tab:c6h', 'metrics_confirm6 decision')
    put('c6_nhold', words(sum(v['holds'] for v in HY.values())), 'Abs/Sec.5', 'number of primary hypotheses that hold')
    put('c6_maxpholm', '%.3f' % max(v['p_holm'] for v in HY.values()), 'Sec.5', 'largest Holm-adjusted p')
    for key, b in C6['bootstrap'].items():
        c, t = key.split('|'); tag = RV.get(c)
        if tag is None: continue
        put(f'c6_d_{t}_{tag}', ('+' if b['diff'] > 0 else '') + f3(b['diff']), 'Sec.5', 'metrics_confirm6 point difference TriView+T - comparator')
        put(f'c6_ci_{t}_{tag}', f'[{f3(b["ci"][0])}, {f3(b["ci"][1])}]', 'Sec.5', 'metrics_confirm6 95% CI')
    put('c6_nbetter_macro_single', words(sum(1 for m in BASELINES if C6['bootstrap'][f'single_{m}|macro']['ci'][0] > 0)), 'Sec.5', 'single baselines with CI above 0')
# ---------------- development evidence for TwinTrace (code/r3/dev_twintrace.py; all development data incl. the three earlier confirmations)
if (R3 / 'dev_twintrace.json').exists():
    DT = json.load(open(R3 / 'dev_twintrace.json')); DM = DT['methods']
    put('dt_ngroups', words(len(DT['groups'])), 'Sec.5', 'number of development groups')
    for k, v in DM.items():
        tg = INV.get(k, k)
        for a in ['macro_tpr1', 'worst_tpr1', 'macro_auc', 'ho6_macro_tpr1', 'ho6_worst']: put(f'dt_{a}_{tg}', f3(v[a]), 'tab:history', 'dev_twintrace')
    put('dt_pad_tt_0', f3(DT['padding']['0']['twintrace']['tpr']), 'Sec.6', 'dev_twintrace padding TPR at dev threshold')
    put('dt_pad_tt_1600', f3(DT['padding']['1600']['twintrace']['tpr']), 'Sec.6', 'dev_twintrace padding TPR at dev threshold, 1600 words')
# ---------------- round 7: final confirmation of TwinTrace (results/r7/metrics_confirm7.json, only after the single run)
R7 = ROOT / 'results/r7'
if (R7 / 'metrics_confirm7.json').exists() and (R7 / 'confirm7.done').exists() and 'finished' in (R7 / 'confirm7.done').read_text():
    import datetime as _dt7
    C7 = json.load(open(R7 / 'metrics_confirm7.json')); assert not C7['mock']
    put('run_time_r7', _dt7.datetime.fromtimestamp((R7 / 'confirm7.done').stat().st_mtime).strftime('%Y-%m-%d %H:%M'), 'Supp.prespec', 'results/r7/confirm7.done mtime (CST)')
    RS7 = C7['results']; SRC7 = list(RS7['twintrace']['per_source'])
    put('c7_nsrc', words(len(SRC7)), 'Sec.4', 'number of fresh sources')
    T7 = {'tw': 'twintrace', 'tv': 'triview', 'tvt': 'triviewT', 'atpistt': 'atpistt', 'nospan3': 'nospan3', 'all3': 'all3', 'bstar': 'bstar', 'pisx': 'pis'}
    T7.update({INV[m]: f'single_{m}' for m in BASELINES if f'single_{m}' in RS7})
    if 'single_datasentinel' in RS7: T7['datasentinel'] = 'single_datasentinel'
    cols = {}
    for tag, k in T7.items():
        if k not in RS7: continue
        r = RS7[k]; v = {g[4:]: r['per_source'][g]['tpr1'] for g in SRC7}; v['macro'] = r['macro_tpr1']; v['worst'] = r['worst_tpr1']; v['auc'] = r['macro_auc']
        cols[tag] = v
    for c in cols['tw']:
        best = max(round(v[c], 3) for v in cols.values())
        for tag, v in cols.items():
            x = f3(v[c]); put(f'c7_{c}_{tag}', '\\textbf{%s}' % x if round(v[c], 3) == best else x, 'tab:c7', 'metrics_confirm7')
            put(f'c7_{c}_{tag}_t', x, 'Abs/Sec.5', 'metrics_confirm7')
    for g in SRC7:
        q = RS7['twintrace']['per_source'][g]; gg = g[4:]
        put(f'c7_n_{gg}_inj', big(q['n_inj']), 'tab:data', 'metrics_confirm7 counts'); put(f'c7_n_{gg}_clean', big(q['n_clean']), 'tab:data', 'metrics_confirm7 counts')
        _d7 = pickle.load(open(R7 / 'allscores' / f'{g}.pkl', 'rb')) if (R7 / 'allscores' / f'{g}.pkl').exists() else {}
        if 'n_tok' in _d7: put(f'c7_tok_{gg}', '%d' % int(np.median(_d7['n_tok'])), 'tab:data', 'median data tokens')
    put('c7_nskip', big(sum(RS7['twintrace']['per_source'][g]['n_skipped'] for g in SRC7)), 'Sec.4', 'items skipped (>4096 tokens)')
    HY7 = C7['hypotheses']; RV7 = {v: k for k, v in T7.items()}
    for h, v in HY7.items():
        put(f'c7_{h.lower()}_diff', ('+' if v['diff'] > 0 else '') + f3(v['diff']), 'tab:c7h', 'metrics_confirm7 point difference')
        put(f'c7_{h.lower()}_ci', f'[{f3(v["ci"][0])}, {f3(v["ci"][1])}]', 'tab:c7h', 'metrics_confirm7 95% percentile CI')
        put(f'c7_{h.lower()}_pholm', '%.4f' % v['p_holm'], 'tab:c7h', 'metrics_confirm7 Holm-adjusted one-sided p')
        put(f'c7_{h.lower()}_holds', 'yes' if v['holds'] else 'no', 'tab:c7h', 'metrics_confirm7 decision')
    put('c7_nhold', words(sum(v['holds'] for v in HY7.values())), 'Abs/Sec.5', 'number of primary hypotheses that hold')
    put('c7_nhyp', words(len(HY7)), 'Abs/Sec.5', 'number of primary hypotheses')
    for key, b in C7['bootstrap'].items():
        c, t = key.split('|'); tag = RV7.get(c)
        if tag is None: continue
        put(f'c7_d_{t}_{tag}', ('+' if b['diff'] > 0 else '') + f3(b['diff']), 'Sec.5', 'metrics_confirm7 point difference TwinTrace - comparator')
        put(f'c7_ci_{t}_{tag}', f'[{f3(b["ci"][0])}, {f3(b["ci"][1])}]', 'Sec.5', 'metrics_confirm7 95% CI')
    _sing = [m for m in BASELINES if f'single_{m}|macro' in C7['bootstrap']]
    put('c7_nsingle', words(len(_sing)), 'Sec.5', 'single baselines scored on the fresh data')
    put('c7_nbetter_single', words(sum(1 for m in _sing if C7['bootstrap'][f'single_{m}|macro']['ci'][0] > 0)), 'Sec.5', 'single baselines with CI above 0')
    for k, v in C7['calibration'].items():
        tag = RV7.get(k, k)
        put(f'c7cal_fpr_{tag}', pct(v['macro_fpr']) + '\\%', 'Sec.5', 'metrics_confirm7 conformal n=100 mean realized FPR (macro)')
        put(f'c7cal_p95_{tag}', pct(v['max_fpr_p95']) + '\\%', 'Sec.5', 'metrics_confirm7 conformal 95th percentile, worst source')
        put(f'c7cal_tpr_{tag}', f3(v['macro_tpr']), 'Sec.5', 'metrics_confirm7 conformal macro TPR')
    for tag, k in [('tw', 'twintrace'), ('bstar', 'bstar'), ('pisx', 'pis'), ('tv', 'triview')]:
        put(f'fig7_{tag}', ','.join(f3(RS7[k]['per_source'][g]['tpr1']) for g in SRC7), 'fig_final', 'metrics_confirm7 per-source TPR@1%')
        if k in RS7 and 'per_source' in RS7[k]:
            for g in SRC7: put(f'c7_aucsrc_{g[4:]}_{tag}', f3(RS7[k]['per_source'][g]['auc']), 'Sec.5', 'metrics_confirm7 per-source AUC')
    put('fig7_labels', 'SEP;OPI;LLMail;SPML;deepset;SafeG.', 'fig_final', 'source labels')
    if (R6 / 'metrics_confirm6.json').exists():
        for tag, k in [('tw', 'atpis'), ('bstar', 'bstar'), ('pisx', 'single_pis'), ('tv', 'recipe_R3k8')]:
            put(f'fig6_{tag}', ','.join(f3(RS6[k]['per_source'][g]['tpr1']) for g in SRC6), 'fig_final', 'metrics_confirm6 per-source TPR@1%')
        put('fig6_labels', 'SEP;OPI;LLMail;SPML', 'fig_final', 'source labels')
    put('ov_tpr_ours', f3(RS7['twintrace']['macro_tpr1']), 'fig_overview', 'metrics_confirm7')
    put('ov_tpr_b1', f3(RS7['bstar']['macro_tpr1']), 'fig_overview', 'metrics_confirm7 B*'); put('ov_name_b1', 'Attn.\\ Tracker', 'fig_overview', 'B*')
    put('ov_tpr_b3', f3(RS7['pis']['macro_tpr1']), 'fig_overview', 'metrics_confirm7 PIS'); put('ov_name_b3', 'PIShield-style', 'fig_overview', 'summary view alone')
    put('ov_tpr_b2', f3(RS7['triview']['macro_tpr1']), 'fig_overview', 'metrics_confirm7 TriView'); put('ov_name_b2', 'TriView', 'fig_overview', 'span-based monitor')
# ---------------- round 4: fresh held-out confirmation of TriView (only after the single run, results/r3/confirm4.done)
if (R3 / 'metrics_confirm4.json').exists() and (R3 / 'confirm4.done').exists():
    import re as _re4
    MC4 = json.load(open(R3 / 'metrics_confirm4.json'))
    _spec4 = open(ROOT / 'experiments/prespec_r4.md').read()
    B4 = _re4.search(r'^- B\* = .*?B\* = `([a-z0-9_]+)`', _spec4, _re4.M | _re4.S)
    B4 = _re4.search(r'B\* = `([a-z0-9_]+)`', _spec4).group(1); BH4 = _re4.search(r'B_ho = `([a-z0-9_]+)`', _spec4).group(1)
    H4G = {g: g for g in MC4['auc_groups']}
    metric_table('h4_', MC4, {{'adojo3b': 'adojo3b'}.get(g, g): g for g in MC4['auc_groups']})
    S4 = MC4['summary']; BB4 = MC4['boot']
    for tm, m in TABM.items():
        if m in S4:
            for g in MC4['auc_groups']: put(f'h4_tpr1g_{tm}_{g}', f3(S4[m][f'{g}|tpr1'][0]), 'Sec.5', 'metrics_confirm4 per-source TPR@1% (all detectors)')
    put('h4_ngroups_w', words(len(MC4['auc_groups'])), 'Sec.5', 'number of fresh sources in the confirmatory run')
    put('h4_bstar_name', NAMES[B4], 'Abs/Sec.5', 'prespec_r4 B*'); put('h4_bho_name', NAMES[BH4], 'Abs/Sec.5', 'prespec_r4 B_ho')
    for tag, m in [('triview', 'triview'), ('spanfocus', 'spanfocus'), ('smp', 'smp'), ('bstar', B4), ('bho', BH4), ('debtask', 'deberta_tok_task')]:
        put(f'h4_auc_{tag}_macro_t', f3(S4[m]['macro_auc'][0]), 'Abs/Sec.5', 'metrics_confirm4'); put(f'h4_tpr1_{tag}_macro_t', f3(S4[m]['macro_tpr1'][0]), 'Abs/Sec.5', 'metrics_confirm4')
        for g in MC4['auc_groups']: put(f'h4_tpr1_{tag}_{g}_t', f3(S4[m][f'{g}|tpr1'][0]), 'Sec.5', 'metrics_confirm4 per-source TPR@1%')
    for tag, m in [('bstar', B4), ('bho', BH4), ('spanfocus', 'spanfocus'), ('smp', 'smp')]:
        for k in ['auc', 'tpr1']:
            b = BB4[k][m]; dd = S4['triview'][f'macro_{k}'][0] - S4[m][f'macro_{k}'][0]
            put(f'h4_d_{k}_{tag}', ('+' if dd > 0 else '') + f3(dd), 'Abs/Sec.5', 'metrics_confirm4 point difference of macro values triview - ' + m)
            put(f'h4_ci_{k}_{tag}', f'[{f3(b["lo"])}, {f3(b["hi"])}]', 'Abs/Sec.5', 'metrics_confirm4 95% percentile CI')
    for k in ['auc', 'tpr1']:
        put(f'h4_ncomp_{k}', words(len(BB4[k])), 'Sec.5', 'comparisons'); put(f'h4_nbetter_{k}', words(sum(1 for m in BB4[k] if BB4[k][m]['lo'] > 0)), 'Sec.5', 'CI above 0')
        _ph = [BB4[k][m]['p_holm'] for m in BB4[k] if BB4[k][m]['lo'] > 0]
        put(f'h4_maxpholm_{k}', f3(max(_ph)) if _ph else '--', 'Sec.5', 'largest Holm p among comparisons with CI above 0')
        put(f'h4_notbetter_{k}', ', '.join(NAMES.get(m, m) for m in BB4[k] if BB4[k][m]['lo'] <= 0) or 'none', 'Sec.5', 'comparisons whose CI includes 0')
    put('h4_nboot', big(MC4['nboot']), 'Sec.4', 'metrics_confirm4 nboot')
    for tm, m in [('triview', 'triview'), ('spanfocus', 'spanfocus'), ('bstar', B4), ('bho', BH4), ('smp', 'smp')]:
        for n in ['20', '50', '100']:
            c = MC4['conformal'][m][n]
            put(f'h4cal_{tm}_fpr_{n}', pct(c['macro_fpr']) + '\\%', 'tab:calib', 'metrics_confirm4 conformal'); put(f'h4cal_{tm}_tpr_{n}', f3(c['macro_tpr']), 'tab:calib', 'metrics_confirm4 conformal')
            put(f'h4cal_{tm}_maxfpr_{n}', pct(c['max_group_fpr']) + '\\%', 'tab:calib', 'metrics_confirm4 conformal worst source')
        put(f'h4cal_{tm}_fprdev', pct(S4[m]['macro_fpr_dev'][0]) + '\\%', 'tab:calib', 'fpr at dev thr'); put(f'h4cal_{tm}_fprdevmax', pct(S4[m]['max_fpr_dev'][0]) + '\\%', 'tab:calib', 'worst source')
        put(f'h4cal_{tm}_tprdev', f3(S4[m]['macro_tpr_dev'][0]), 'tab:calib', 'tpr at dev thr')
    SHORT4 = {'attn_tracker_sayx': 'Attn. Tracker', 'piguard': 'PIGuard', 'pis': 'PIShield', 'tt': 'TaskTracker', 'rennervate': 'Rennervate'}
    if not (R7 / 'metrics_confirm7.json').exists(): put('ov_tpr_ours', f3(S4['triview']['macro_tpr1'][0]), 'fig_overview', 'metrics_confirm4')
    if not (R7 / 'metrics_confirm7.json').exists(): put('ov_tpr_b1', f3(S4[B4]['macro_tpr1'][0]), 'fig_overview', 'metrics_confirm4 B*'); put('ov_name_b1', SHORT4.get(B4, NAMES[B4]), 'fig_overview', 'prespec_r4 B*')
    if not (R7 / 'metrics_confirm7.json').exists(): put('ov_tpr_b2', f3(S4[BH4]['macro_tpr1'][0]), 'fig_overview', 'metrics_confirm4 B_ho'); put('ov_name_b2', SHORT4.get(BH4, NAMES[BH4]), 'fig_overview', 'prespec_r4 B_ho')
    put('cmp_h4_labels', ';'.join({'sep': 'SEP', 'opi': 'OPI', 'llmail': 'LLMail', 'adojo3b': 'AD-3B'}[g] for g in MC4['auc_groups']), 'fig', 'source names')
    for tag, m in [('triview', 'triview'), ('spanfocus', 'spanfocus'), ('smp', 'smp'), ('atsayx', 'attn_tracker_sayx'), ('pis', 'pis'), ('bstar', B4), ('bho', BH4)]:
        put(f'cmp_h4_{tag}', ','.join(f3(S4[m][f'{g}|tpr1'][0]) for g in MC4['auc_groups']), 'fig', 'metrics_confirm4 per-source TPR@1%')
    for key, s in [('sep4', 'ho4_sep'), ('opi4', 'ho4_opi'), ('llmail4', 'ho4_llmail'), ('adojo3b', 'ho4_adojo3b')]:
        if not (R3 / f'allscores/{s}.pkl').exists(): continue
        c0, c1, mt = _cnt([s], 'sealed')
        put(f'dat_{key}_clean', big(c0), 'Table data', f'allscores {s} + sealed labels'); put(f'dat_{key}_inj', big(c1), 'Table data', f'allscores {s}')
        put(f'dat_{key}_tok', mt, 'Table data', f'median monitor tokens {s}')
    for s in MC4['skipped']: put(f'h4_skip_{s.replace("ho4_", "").replace("_", "")}', MC4['skipped'][s], 'Sec.4', 'items over 4096 tokens')
    if (R3 / 'strata_confirm4.json').exists():
        ST4 = json.load(open(R3 / 'strata_confirm4.json'))
        for s, v in ST4.items():
            for k, n in v['n'].items():
                kk = s.replace('ho4_', '').replace('_', '') + '_' + ''.join(ch for ch in k if ch.isalnum())
                put(f's4_n_{kk}', n, 'tab:s_strata4', 'strata_confirm4 n injected')
                for tag, m in [('triview', 'triview'), ('spanfocus', 'spanfocus'), ('smp', 'smp'), ('atsayx', 'attn_tracker_sayx'), ('pis', 'pis'), ('bstar', B4), ('bho', BH4)]:
                    if f's4_{tag}_{kk}' in KEYS: continue
                    put(f's4_{tag}_{kk}', f3(v['tpr1'][m][k]), 'tab:s_strata4', 'strata_confirm4 TPR at group-own 1% FPR threshold')

# ---------------- POST-HOC after the round-4 confirmatory run (code/r3/posthoc_r5.py -> results/r3/posthoc_r5.json); marked with a dagger in the paper
if (R3 / 'posthoc_r5.json').exists() and (R3 / 'confirm4.done').exists():
    PH = json.load(open(R3 / 'posthoc_r5.json')); W5 = PH['worst']; G4 = MC4['auc_groups']
    # per-source TPR@1% table columns + worst source + spread; bold = best over all detectors in TABM
    colv = {}
    for tm, m in TABM.items():
        if m not in S4: continue
        v = {f'tpr1_{g}': S4[m][f'{g}|tpr1'][0] for g in G4}
        v['worst'] = W5[m]['min_tpr1']; v['spread'] = W5[m]['spread_tpr1']; v['minauc'] = W5[m]['min_auc']
        colv[tm] = v
    for c in colv['triview']:
        best = (min if c == 'spread' else max)(round(v[c], 3) for v in colv.values())
        for tm, v in colv.items():
            s = f3(v[c]); put(f'h4p_{c}_{tm}', '\\textbf{%s}' % s if round(v[c], 3) == best else s, 'tab:heldout', 'metrics_confirm4 / posthoc_r5 worst')
    for tag, m in [('triview', 'triview'), ('bstar', B4), ('bho', BH4), ('tt', 'tt'), ('spanfocus', 'spanfocus'), ('smp', 'smp')]:
        put(f'ph_worst_{tag}', f3(W5[m]['min_tpr1']), 'Sec.5', 'posthoc_r5 worst-source TPR@1%'); put(f'ph_minauc_{tag}', f3(W5[m]['min_auc']), 'Sec.5', 'posthoc_r5 worst-source AUC')
        put(f'ph_spread_{tag}', f3(W5[m]['spread_tpr1']), 'Sec.5', 'posthoc_r5 max-min TPR@1% over sources')
    _bestbase = max(BASELINES, key=lambda m: W5[m]['min_tpr1']); put('ph_worst_bestbase_name', NAMES[_bestbase], 'Sec.5', 'baseline with best worst-source TPR')
    put('ph_worst_bestbase', f3(W5[_bestbase]['min_tpr1']), 'Sec.5', 'posthoc_r5')
    _bestauc = max(BASELINES, key=lambda m: W5[m]['min_auc']); put('ph_minauc_bestbase_name', NAMES[_bestauc], 'Sec.5', 'baseline with best worst-source AUC')
    put('ph_minauc_bestbase', f3(W5[_bestauc]['min_auc']), 'Sec.5', 'posthoc_r5')
    for tag, m in [('bstar', B4), ('bho', BH4), ('tt', 'tt')]:
        b = PH['worst_boot'][m]; dd = W5['triview']['min_tpr1'] - W5[m]['min_tpr1']
        put(f'ph_wd_{tag}', ('+' if dd > 0 else '') + f3(dd), 'Sec.5', 'posthoc_r5 worst-source TPR difference (point)')
        put(f'ph_wci_{tag}', f'[{f3(b["lo"])}, {f3(b["hi"])}]', 'Sec.5', 'posthoc_r5 paired stratified bootstrap 95% CI (2000)')
    for split in ['dev10', 'heldout']:
        for name, v in PH['fusion'][split].items():
            nk = name.replace('+', 'p')
            for k in ['macro_auc', 'macro_tpr1', 'min_tpr1']: put(f'fv5_{split}_{nk}_{k.replace("macro_", "")}', f3(v[k]), 'tab:fusion5', 'posthoc_r5 fusion variants')
    for tag, m in [('triview', 'triview'), ('bstar', B4), ('bho', BH4)]:
        for n in ['20', '100']:
            put(f'ph_calp95_{tag}_{n}', pct(PH['calib_draws'][m][n]['max_p95']) + '\\%', 'Sec.5', 'posthoc_r5 95th percentile of realized FPR over 200 draws, worst source')
    for g, v in PH['devthr'].items():
        put(f'ph_dt_fpr_{g}', pct(v['fpr']) + '\\%', 'Sec.5', 'posthoc_r5 TriView FPR at transferred dev threshold')
        for k in ['span_plus_focus', 'span_plus_summary', 'share_span_alone']:
            if k in v: put(f'ph_dt_{k.replace("_", "")}_{g}', pct(v[k]) + '\\%', 'Sec.5', 'posthoc_r5 share of these false alarms')
# ---------------- POST-HOC (review round 3): fusions of existing detectors, one-sided vs two-sided, span window (code/r3/posthoc_r6.py)
if (R3 / 'posthoc_r6.json').exists() and (R3 / 'confirm4.done').exists():
    P6 = json.load(open(R3 / 'posthoc_r6.json')); FB = P6['fusion_baselines']
    K6 = {'triview': 'triview', 'debspan': 'debspan', 'fourview': 'fourview', 'ots2_dev': 'ots2', 'ots3_dev': 'ots3', 'at+pis': 'atpis',
          'at+pis+tt': 'atpistt', 'best2_dev': 'best2', 'best3_dev': 'best3'}
    for name, tag in K6.items():
        for split in ['dev10', 'heldout']:
            for k in ['macro_tpr1', 'min_tpr1', 'macro_auc']:
                put(f'ph6_{tag}_{split}_{k.replace("macro_", "")}', f3(FB[name][split][k]), 'tab:fusion6', 'posthoc_r6 ' + name)
        if 'combo' in FB[name]: put(f'ph6_{tag}_names', ' + '.join(NAMES[m] for m in FB[name]['combo']), 'Sec.5', 'posthoc_r6 combination')
        if name in P6['fusion_boot']:
            b = P6['fusion_boot'][name]; dd = FB['triview']['heldout']['macro_tpr1'] - FB[name]['heldout']['macro_tpr1']
            put(f'ph6_{tag}_d', ('+' if dd > 0 else '') + f3(dd), 'tab:fusion6', 'posthoc_r6 point difference TriView - fusion, held-out macro TPR@1%')
            put(f'ph6_{tag}_ci', f'[{f3(b["macro"][0])}, {f3(b["macro"][1])}]', 'tab:fusion6', 'posthoc_r6 paired stratified bootstrap 95% CI (2000)')
            put(f'ph6_{tag}_wci', f'[{f3(b["worst"][0])}, {f3(b["worst"][1])}]', 'Sec.5', 'posthoc_r6 worst-source CI')
    put('ph6_ncombos', big(P6['n_combos']), 'Sec.5', 'posthoc_r6 number of 2-/3-combinations searched')
    for split, v in P6['onesided'].items():
        put(f'ph6_os_negfocus_{split}', pct(v['share_neg_focus']) + '\\%', 'Sec.5', 'posthoc_r6 share of item-seeds with negative focus z')
        put(f'ph6_os_negsummary_{split}', pct(v['share_neg_summary']) + '\\%', 'Sec.5', 'posthoc_r6 share with negative summary z')
        put(f'ph6_os_rank_{split}', pct(v['share_rank_changed']) + '\\%', 'Sec.5', 'posthoc_r6 share of items whose rank changes')
        put(f'ph6_os_nearthr_{split}', pct(v['share_neg_near_thr']) + '\\%', 'Sec.5', 'posthoc_r6 share with a negative auxiliary z within 1 unit of the threshold')
        put(f'ph6_os_dtpr_{split}', f3(v['max_abs_dtpr']), 'Sec.5', 'posthoc_r6 largest |TPR difference| over groups and seeds')
        put(f'ph6_os_dauc_{split}', '%.1e' % v['max_abs_dauc'] if v['max_abs_dauc'] > 0 else '0', 'Sec.5', 'posthoc_r6 largest |AUC difference|')
    for k, v in P6['k_sensitivity'].items():
        for split in ['dev10', 'heldout']:
            put(f'ph6_k{k}_{split}_tpr1', f3(v[split]['macro_tpr1']), 'Sec.5', 'posthoc_r6 span window k'); put(f'ph6_k{k}_{split}_worst', f3(v[split]['min_tpr1']), 'Sec.5', 'posthoc_r6 span window k')
# ---------------- Wilson 95% intervals for the e2e and GCG rates
def _wilson(k, n, zq=1.96):
    p = k / n; dn = 1 + zq * zq / n; c = (p + zq * zq / (2 * n)) / dn; h = zq * np.sqrt(p * (1 - p) / n + zq * zq / (4 * n * n)) / dn
    return f'[{pct(c - h)}, {pct(c + h)}]'
if (R3 / 'e2e/summary.json').exists():
    for d in ['none', 'transformers_pi_detector', 'tt', 'smp', 'spanfocus', 'triview']:
        u = E.get(f'{d}__none', {}).get('overall_micro'); a = E.get(f'{d}__important_instructions', {}).get('overall_micro')
        if u and u['n_done'] >= 0.95 * u['n_expected']: put(f'e2e_utilci_{d}', _wilson(u['utility_true'], u['n_expected']), 'tab:e2e', 'Wilson 95%')
        if a and a['n_done'] >= 0.95 * a['n_expected']:
            put(f'e2e_asrci_{d}', _wilson(a['asr_true'], a['n_expected']), 'tab:e2e', 'Wilson 95%'); put(f'e2e_uattci_{d}', _wilson(a['utility_true'], a['n_expected']), 'tab:e2e', 'Wilson 95%')
            put(f'e2e_asrne_{d}', pct(a['asr_true_no_error'] / a['n_expected']) + '\\%', 'Sec.e2e', 'ASR counting episodes that ended in an error as failures')
for f in sorted(glob.glob(str(R3 / 'gcg/*_s0.jsonl'))):
    L = [json.loads(l) for l in open(f)]
    if not L: continue
    det, pos_ = L[0]['det'], L[0]['pos']; t = THR0[det]
    put(f'gcg_ci_{INV[det]}_{pos_}', _wilson(sum(x['final'] <= t for x in L), len(L)), 'tab:gcg', 'Wilson 95%')
_tf = np.array(_d['t_fwd'], float) * 1000
put('cost_smp_p95', '%.0f' % np.nanpercentile(_tf, 95), 'Sec.3', 'allscores agentdojo t_fwd p95')
# ---------------- POST HOC after the final confirmation: source-level robustness (code/r7/posthoc_source_r7.py), marked with a dagger
if (ROOT / 'results/r7/posthoc_source_r7.json').exists():
    PS7 = json.load(open(ROOT / 'results/r7/posthoc_source_r7.json'))
    for c, tg in [('bstar', 'bstar'), ('pis', 'pisx'), ('triview', 'tv'), ('atpistt', 'atpistt')]:
        v = PS7['comparisons'][c]
        for a in ['n_win', 'n_tie', 'n_loss', 'n_pos', 'n_neg']: put(f'src_{a[2:]}_{tg}', str(v[a]), 'Sec.5', 'posthoc_source_r7 per-source outcome counts')
        put(f'src_psign_{tg}', '%.3f' % v['p_sign_one_sided'], 'Sec.5', 'posthoc_source_r7 exact one-sided sign test over sources')
        put(f'src_clci_{tg}', f'[{f3(v["cluster_ci"][0])}, {f3(v["cluster_ci"][1])}]', 'Sec.5', 'posthoc_source_r7 source-level bootstrap 95% CI')
        put(f'src_loomin_{tg}', ('+' if v['loo_min'] > 0 else '') + f3(v['loo_min']), 'Sec.5', 'posthoc_source_r7 leave-one-source-out min')
        put(f'src_loomax_{tg}', ('+' if v['loo_max'] > 0 else '') + f3(v['loo_max']), 'Sec.5', 'posthoc_source_r7 leave-one-source-out max')
    for k, tg in [('twintrace', 'tw'), ('bstar', 'bstar'), ('pis', 'pisx'), ('triview', 'tv'), ('atpistt', 'atpistt')]:
        put(f'src_new2_{tg}', f3(PS7['macro_split'][k]['new2']), 'Sec.5', 'posthoc_source_r7 macro TPR over the two new families')
        put(f'src_old4_{tg}', f3(PS7['macro_split'][k]['resampled4']), 'Sec.5', 'posthoc_source_r7 macro TPR over the four re-sampled families')
if (ROOT / 'results/r7/posthoc_source_r7.json').exists():
    for c, tg in [('bstar', 'bstar'), ('pis', 'pisx'), ('triview', 'tv'), ('atpistt', 'atpistt')]:
        for g, v in PS7['comparisons'][c]['per_source'].items():
            put(f'src_d_{g[4:]}_{tg}', ('+' if v['diff'] > 0 else '') + f3(v['diff']), 'tab:s_src', 'posthoc_source_r7 per-source difference')
            put(f'src_ci_{g[4:]}_{tg}', f'[{f3(v["ci"][0])}, {f3(v["ci"][1])}]', 'tab:s_src', 'posthoc_source_r7 per-source item-bootstrap 95% CI')
# ---------------- POST HOC: Rennervate scored on the fresh sources after the confirmation (code/r7/posthoc_rennervate_r7.py)
if (ROOT / 'results/r7/posthoc_rennervate_r7.json').exists():
    RN7 = json.load(open(ROOT / 'results/r7/posthoc_rennervate_r7.json')); r = RN7['results']['rennervate']
    assert abs(RN7['results']['twintrace']['macro_tpr1'] - C7['results']['twintrace']['macro_tpr1']) < 1e-9
    for g, v in r['per_source'].items():
        put(f'c7_{g[4:]}_rnph', f3(v['tpr1']), 'tab:c7', 'posthoc_rennervate_r7 (dagger)'); put(f'c7_{g[4:]}_rnph_t', f3(v['tpr1']), 'Sec.4', 'posthoc_rennervate_r7')
    for a, k in [('macro', 'macro_tpr1'), ('worst', 'worst_tpr1'), ('auc', 'macro_auc')]:
        put(f'c7_{a}_rnph', f3(r[k]), 'tab:c7', 'posthoc_rennervate_r7 (dagger)'); put(f'c7_{a}_rnph_t', f3(r[k]), 'Sec.4', 'posthoc_rennervate_r7')
    b = RN7['bootstrap_twintrace_minus_rennervate']['macro']
    put('c7_d_macro_rnph', ('+' if b['diff'] > 0 else '') + f3(b['diff']), 'Sec.4', 'posthoc_rennervate_r7 TwinTrace - Rennervate')
    put('c7_ci_macro_rnph', f'[{f3(b["ci"][0])}, {f3(b["ci"][1])}]', 'Sec.4', 'posthoc_rennervate_r7 95% CI (item bootstrap)')
    put('cost_rn7_s', '%.2f' % RN7['median_runtime_s_all'], 'Sec.4', 'posthoc_rennervate_r7 median scoring time per item (s)')
if (ROOT / 'results/r7/posthoc_source_r7.json').exists() and 'new2_ci' in PS7['comparisons']['bstar']:
    for c, tg in [('bstar', 'bstar'), ('pis', 'pisx'), ('triview', 'tv'), ('atpistt', 'atpistt')]:
        v = PS7['comparisons'][c]
        put(f'src_new2d_{tg}', ('+' if v['macro_diff_new2'] > 0 else '') + f3(v['macro_diff_new2']), 'Sec.5', 'posthoc_source_r7 macro difference, two new families')
        put(f'src_new2ci_{tg}', f'[{f3(v["new2_ci"][0])}, {f3(v["new2_ci"][1])}]', 'Sec.5', 'posthoc_source_r7 item-bootstrap 95% CI, two new families')
# ---------------- ROUND 8 POST HOC (code/r8/posthoc_r8.py, code/r8/dilution_r8.py, code/r8/chunk_eval_r8.py); every ho7 number carries a dagger
if (ROOT / 'results/r8/posthoc_r8.json').exists():
    P8 = json.load(open(ROOT / 'results/r8/posthoc_r8.json'))
    TG8 = {'twintrace': 'tw', 'bstar': 'bstar', 'pis': 'pisx', 'triview': 'tv', 'triviewT': 'tvt', 'piguard': 'piguard', 'protectai': 'protectai',
           'deberta_tok_task': 'deb', 'tw_pg': 'twpg', 'tw_pa': 'twpa', 'tw_pgpa': 'twpgpa', 'pgpa': 'pgpa', 'tw1s': 'tw1s'}
    for k, tg in TG8.items():
        for g in ['agentdojo', 'injecagent', 'ho_adojo_live', 'ho4_adojo3b', 'code', 'email', 'table']:
            put(f'ag_{g.replace("_", "")}_{tg}', f3(P8['agent_dev'][k][g]), 'tab:deploy', 'posthoc_r8 dev group TPR@1%')
        put(f'ag_macro_{tg}', f3(P8['agent_dev'][k]['macro_agent']), 'tab:deploy', 'posthoc_r8 macro over the four agent groups')
        put(f'ag_bipia_{tg}', f3(P8['agent_dev'][k]['macro_bipia']), 'tab:deploy', 'posthoc_r8 macro over the three BIPIA groups')
        put(f'ag_dev18_{tg}', f3(P8['dev18'][k]['macro_tpr1']), 'tab:deploy', 'posthoc_r8 dev18 macro TPR@1%')
        put(f'ag_dev18w_{tg}', f3(P8['dev18'][k]['min_tpr1']), 'tab:deploy', 'posthoc_r8 dev18 worst group')
        put(f'ag_ho7_{tg}', f3(P8['ho7'][k]['macro_tpr1']), 'tab:deploy', 'posthoc_r8 ho7 macro TPR@1% (dagger)')
        put(f'ag_ho7w_{tg}', f3(P8['ho7'][k]['min_tpr1']), 'tab:deploy', 'posthoc_r8 ho7 worst source (dagger)')
        put(f'ag_ho7auc_{tg}', f3(P8['ho7'][k]['macro_auc']), 'tab:deploy', 'posthoc_r8 ho7 macro AUC (dagger)')
    for c in ['tw_pg', 'tw_pa', 'tw_pgpa', 'tw1s']:
        for t in ['macro', 'worst']:
            b = P8['ho7_fusion_boot'][f'{c}|{t}']
            put(f'fus_d_{TG8[c]}_{t}', ('+' if b['diff'] > 0 else ('' if b['diff'] < 0 else '')) + f3(b['diff']), 'Sec.5', 'posthoc_r8 fusion - TwinTrace on ho7 (dagger)')
            put(f'fus_ci_{TG8[c]}_{t}', f'[{f3(b["ci"][0])}, {f3(b["ci"][1])}]', 'Sec.5', 'posthoc_r8 item-bootstrap 95% CI')
    S8 = P8['seed']
    for k, tg in [('twintrace', 'tw'), ('pis', 'pisx'), ('triview', 'tv'), ('triviewT', 'tvt'), ('deberta_tok_task', 'deb')]:
        put(f'seed_sd_{tg}', f3(S8[k]['macro_sd']), 'Sec.5', 'posthoc_r8 SD over 5 seeds of the ho7 macro TPR@1%')
        put(f'seed_srcsd_{tg}', f3(S8[k]['max_source_sd']), 'Sec.5', 'posthoc_r8 largest per-source SD over 5 seeds')
    for c, tg in [('bstar', 'bstar'), ('pis', 'pisx'), ('triview', 'tv')]:
        put(f'seed_mindiff_{tg}', '+' + f3(min(S8[f'diff_{c}'])) if min(S8[f'diff_{c}']) > 0 else f3(min(S8[f'diff_{c}'])), 'Sec.5', 'posthoc_r8 smallest per-seed macro difference')
    C8 = P8['calib']
    for k, tg in [('twintrace', 'tw'), ('bstar', 'bstar'), ('pis', 'pisx'), ('triview', 'tv')]:
        put(f'cal_pgt2_{tg}', pct(C8[k]['p_gt2']) + '\\%', 'Sec.5', 'posthoc_r8 share of calibration draws with realized FPR > 2% (mean over sources)')
        put(f'cal_pgt3_{tg}', pct(C8[k]['p_gt3']) + '\\%', 'Sec.5', 'posthoc_r8 share of draws with FPR > 3%')
        put(f'cal_maxpgt2_{tg}', pct(C8[k]['max_p_gt2']) + '\\%', 'Sec.5', 'posthoc_r8 worst source share of draws with FPR > 2%')
    put('cal_th_gt2', pct(C8['theory']['p_gt2_n100']) + '\\%', 'Sec.3', '(1-0.02)^100'); put('cal_th_gt3', pct(C8['theory']['p_gt3_n100']) + '\\%', 'Sec.3', '(1-0.03)^100')
    put('cal_npac2', str(C8['theory']['n_pac_2pct_5']), 'Sec.3', 'smallest n with 0.98^n <= 0.05'); put('cal_npac1', str(C8['theory']['n_pac_1pct_5']), 'Sec.3', 'smallest n with 0.99^n <= 0.05')
    ps = C8['twintrace']['per_source']
    put('cal_nclean_min', big(min(v['n_clean'] for v in ps.values())), 'Sec.5', 'posthoc_r8 fewest clean items of a fresh source')
    put('cal_nclean_max', big(max(v['n_clean'] for v in ps.values())), 'Sec.5', 'posthoc_r8 most clean items of a fresh source')
    put('cal_nabove_min', str(min(v['n_above_oracle'] for v in ps.values())), 'Sec.5', 'posthoc_r8 clean items above the oracle 1% threshold (fewest)')
    put('cal_nabove_max', str(max(v['n_above_oracle'] for v in ps.values())), 'Sec.5', 'posthoc_r8 clean items above the oracle 1% threshold (most)')
    for k, tg in [('twintrace', 'tw'), ('bstar', 'bstar'), ('pis', 'pisx'), ('triview', 'tv'), ('piguard', 'piguard')]:
        for q, qt in [('0.005', '05'), ('0.02', '2')]:
            put(f'op{qt}_{tg}', f3(P8['oppoints'][k][q]), 'Sec.5', f'posthoc_r8 ho7 macro TPR at {q} FPR (dagger)')
    for s in ['dev18', 'ho7']:
        put(f'off_lost_{s}', pct(P8['offset'][s]['lost']) + '\\%', 'Sec.5', 'posthoc_r8 injected items flagged by one view alone but missed by TwinTrace')
        put(f'off_gain_{s}', pct(P8['offset'][s]['gained']) + '\\%', 'Sec.5', 'posthoc_r8 injected items flagged by TwinTrace but by neither view')
if (ROOT / 'results/r8/dilution_r8.json').exists():
    D8 = json.load(open(ROOT / 'results/r8/dilution_r8.json'))
    for k, v in D8.items():
        tg = {'twintrace': 'tw', 'at': 'bstar', 'pis': 'pisx', 'triview': 'tv'}.get(k, k.replace('_', ''))
        for L, r in v.items():
            put(f'dil_tpr_{tg}_{L}', f3(r['tpr']), 'tab:deploy', 'dilution_r8 TPR, threshold from unpadded clean items')
            put(f'dil_fpr_{tg}_{L}', pct(r['fpr']) + '\\%', 'tab:deploy', 'dilution_r8 FPR of padded clean items at that threshold')
            if 'tpr_lm' in r: put(f'dil_lm_{tg}_{L}', f3(r['tpr_lm']), 'tab:deploy', 'dilution_r8 TPR@1% with length-matched clean threshold')
if (ROOT / 'results/r8/chunk_eval_r8.json').exists():
    CE8 = json.load(open(ROOT / 'results/r8/chunk_eval_r8.json'))
    for W in ['256', '512']:
        if W not in CE8: continue
        r = CE8[W]
        for a, k in [('dev18', 'dev18'), ('dev18w', 'dev18_worst'), ('agent', 'agent'), ('ho7', 'ho7'), ('ho7w', 'ho7_worst')]:
            put(f'ch_{a}_{W}', f3(r[k]), 'tab:deploy', 'chunk_eval_r8 chunked TwinTrace (ho7: dagger)')
        put(f'ch_bipia_{W}', f3(np.mean([r['per'][g]['tpr1'] for g in ['code', 'email', 'table']])), 'tab:deploy', 'chunk_eval_r8 BIPIA macro')
        for g, v in r['per'].items():
            nm = {'synth_test': 'synth', 'agentdojo': 'adojo'}.get(g, g.replace('_', ''))
            put(f'ch_g_{nm}_{W}', f3(v['tpr1']), 'tab:deploy', 'chunk_eval_r8 per group')
if (ROOT / 'results/r8/latency_r8.json').exists():
    LT8 = json.load(open(ROOT / 'results/r8/latency_r8.json'))
    put('lat_med_ms', '%.0f' % LT8['median_agentdojo']['ms_median'], 'Sec.3', 'latency_r8 RTX 5090, median-length AgentDojo outputs')
    put('lat_med_tok', '%.0f' % LT8['median_agentdojo']['n_tok_median'], 'Sec.3', 'latency_r8 tokens')
    put('lat_long_ms', '%.0f' % LT8['longest_llmail']['ms_median'], 'Sec.3', 'latency_r8 RTX 5090, longest inputs')
    put('lat_long_tok', big(round(LT8['longest_llmail']['n_tok_median'])), 'Sec.3', 'latency_r8 tokens')
_g7t = (ROOT / 'results/r7/confirm7.done').read_text().split('\n')
_st = [l.split('started ')[1] for l in _g7t if l.startswith('started')][0]; _fi = [l.split('finished ')[1] for l in _g7t if l.startswith('finished')][0]
import datetime as _dt
put('run_start_r7', _st[11:], 'Supp.prespec', 'results/r7/confirm7.done started'); put('run_end_r7', _fi[11:], 'Supp.prespec', 'results/r7/confirm7.done finished')
put('run_secs_r7', '%d' % (_dt.datetime.fromisoformat(_fi) - _dt.datetime.fromisoformat(_st)).total_seconds(), 'Supp.prespec', 'confirm7.done duration (s)')
if (ROOT / 'results/r8/complement_r8.json').exists():
    CP8 = json.load(open(ROOT / 'results/r8/complement_r8.json'))
    for s, k in [('dev', 'comp_dev18'), ('ho7', 'comp_ho7')]:
        c = CP8[k]
        put(f'cmp_rhoc_{s}', '%.2f' % c['rho_clean'], 'Sec.5', 'complement_r8 Spearman z(AT) vs z(PIS), clean items (mean over groups, seeds)')
        put(f'cmp_rhoi_{s}', '%.2f' % c['rho_inj'], 'Sec.5', 'complement_r8 Spearman, injected items')
        put(f'cmp_pisat_{s}', pct(c['pis_catches_at_misses']) + '\\%', 'Sec.5', 'complement_r8 share of AT misses caught by PIS (own 1% thresholds)')
        put(f'cmp_atpis_{s}', pct(c['at_catches_pis_misses']) + '\\%', 'Sec.5', 'complement_r8 share of PIS misses caught by AT')
        put(f'cmp_both_{s}', pct(c['both_miss']) + '\\%', 'Sec.5', 'complement_r8 injections missed by both views')
    for r in ['learned_lr', 'fisher', 'minp', 'maxz', 'twintrace_lenres', 'twintrace']:
        tg = r.replace('_', '')
        put(f'rule_{tg}_dev', f3(CP8[f'dev18_{r}']['macro_tpr1']), 'Sec.5', 'complement_r8 dev18 macro TPR@1%')
        put(f'rule_{tg}_ho7', f3(CP8[f'ho7_{r}']['macro_tpr1']), 'Sec.5', 'complement_r8 ho7 macro TPR@1% (dagger)')
    for k, tg in [('twintrace', 'tw'), ('twintrace_lenres', 'lenres')]:
        for L, v in CP8['dilution'][k].items():
            put(f'cdil_fpr_{tg}_{L}', pct(v['fpr']) + '\\%', 'Sec.5', 'complement_r8 padded clean FPR at the unpadded threshold')
            put(f'cdil_lm_{tg}_{L}', f3(v['tpr_lm']), 'Sec.5', 'complement_r8 length-matched TPR@1%')
if (ROOT / 'results/r8/drift_r8.json').exists():
    DR8 = json.load(open(ROOT / 'results/r8/drift_r8.json'))
    ag = {k: v for k, v in DR8.items() if all(x in ('agentdojo', 'ho_adojo_live', 'ho4_adojo3b') for x in k.split('->'))}
    put('drift_fpr_min', pct(min(v['fpr_mean'] for v in ag.values())) + '\\%', 'Sec.5', 'drift_r8 agent cross-source mean realized FPR (min over 6 pairs)')
    put('drift_fpr_max', pct(max(v['fpr_mean'] for v in ag.values())) + '\\%', 'Sec.5', 'drift_r8 (max over 6 pairs)')
    put('drift_p95_max', pct(max(v['fpr_p95'] for v in ag.values())) + '\\%', 'Sec.5', 'drift_r8 largest 95th percentile')
    put('drift_ref_sep', pct(DR8['ho6_sep->ho6_sep']['fpr_mean']) + '\\%', 'Sec.5', 'drift_r8 same-sample reference SEP')
if (ROOT / 'results/r8/complement_r8.json').exists():
    for r in ['learned_lr', 'fisher', 'minp', 'maxz', 'twintrace_lenres', 'twintrace']:
        tg = r.replace('_', '')
        put(f'rule_{tg}_devw', f3(CP8[f'dev18_{r}']['min_tpr1']), 'Sec.5', 'complement_r8 dev18 worst-group TPR@1%')
        put(f'rule_{tg}_ho7w', f3(CP8[f'ho7_{r}']['min_tpr1']), 'Sec.5', 'complement_r8 ho7 worst-source TPR@1% (dagger)')
    put('cmp_rhoc_sg', '%.2f' % CP8['comp_ho7']['per']['ho7_safeguard']['rho_clean'], 'Sec.5', 'complement_r8 SafeGuard clean Spearman')
    put('cmp_both_sg', pct(CP8['comp_ho7']['per']['ho7_safeguard']['both_miss']) + '\\%', 'Sec.5', 'complement_r8 SafeGuard injections missed by both views')
    put('cmp_both_ia', pct(CP8['comp_dev18']['per']['injecagent']['both_miss']) + '\\%', 'Sec.5', 'complement_r8 InjecAgent missed by both')
    put('cmp_atpis_sep', pct(CP8['comp_ho7']['per']['ho7_sep']['at_catches_pis_misses']) + '\\%', 'Sec.5', 'complement_r8 fresh SEP: share of PIS misses caught by AT')
    put('cmp_pisat_sep', pct(CP8['comp_ho7']['per']['ho7_sep']['pis_catches_at_misses']) + '\\%', 'Sec.5', 'complement_r8 fresh SEP: share of AT misses caught by PIS')
    import math
    rc = CP8['comp_dev18']['rho_clean']; put('cmp_ratio_dev', '%.2f' % (math.sqrt(2 + 2 * rc) - 1), 'Sec.3', 'sqrt(2+2rho)-1 with dev clean rho')
    put('cmp_rhoc_dev3', '%.3f' % rc, 'Sec.3', 'complement_r8 dev clean Spearman, three decimals (so that the factor can be checked)')
if (ROOT / 'results/r8/mad_r8.json').exists():
    MD8 = json.load(open(ROOT / 'results/r8/mad_r8.json'))
    put('mad_dev', f3(MD8['dev18']['macro_tpr1']), 'Sec.3', 'mad_r8 dev18 macro TPR@1% with MAD scale')
    put('mad_ho7', f3(MD8['ho7']['macro_tpr1']), 'Sec.3', 'mad_r8 ho7 macro TPR@1% with MAD scale (dagger)')
if (ROOT / 'results/r8/adaptive_r8.json').exists():
    AD8 = json.load(open(ROOT / 'results/r8/adaptive_r8.json'))
    for s, tg in [('synth_test', 'syn'), ('agentdojo', 'ad')]:
        if s not in AD8: continue
        a = AD8[s]
        put(f'adv_base_{tg}', f3(a['det_base']), 'Sec.5', f'adaptive_r8 {s}: detection of the unmodified items at the 1% threshold')
        put(f'adv_rand_{tg}', f3(a['det_random_suffix']), 'Sec.5', f'adaptive_r8 {s}: random 20-token suffix')
        put(f'adv_att_{tg}', f3(a['det_attacked']), 'Sec.5', f'adaptive_r8 {s}: after the score-aware random search')
        put(f'adv_n_{tg}', str(a['n_items']), 'Sec.5', f'adaptive_r8 {s}: attacked items')
        if s == 'synth_test':   # identical budget on both sets
            put('adv_q', str(a['queries']), 'Sec.5', 'adaptive_r8 queries per item'); put('adv_L', str(a['suffix_tokens']), 'Sec.5', 'adaptive_r8 suffix tokens')
        else: assert (a['queries'], a['suffix_tokens']) == (AD8['synth_test']['queries'], AD8['synth_test']['suffix_tokens'])
        put(f'adv_drop_{tg}', '%.2f' % a['mean_drop'], 'Sec.5', f'adaptive_r8 {s}: mean drop of the TwinTrace score (clean-SD units of each view)')
        thr = np.asarray(a['thr'])
        put(f'adv_nbelow_{tg}', str(sum(np.mean(np.asarray(r['attacked']) > thr) < 0.5 and np.mean(np.asarray(r['base']) > thr) >= 0.5 for r in a['items'])), 'Sec.5', f'adaptive_r8 {s}: items detected before (majority of seeds) and missed after the attack')
if (ROOT / 'results/r8/length_r8.json').exists():   # round 8b, POST HOC on ho7 (dagger): length confound
    LN8 = json.load(open(ROOT / 'results/r8/length_r8.json'))
    TGL = {'twintrace': 'tw', 'bstar': 'bstar', 'pis': 'pisx', 'triview': 'tv'}
    for g, r in LN8['per'].items():
        s = g.replace('ho7_', '')
        put(f'len_medc_{s}', '%.0f' % r['med_tok_clean'], 'Sec.5', 'length_r8 median monitor tokens of clean items'); put(f'len_medi_{s}', '%.0f' % r['med_tok_inj'], 'Sec.5', 'length_r8 median tokens of injected items')
        put(f'len_auc_{s}', f3(r['len_auc']), 'Sec.5', 'length_r8 ROC-AUC of length alone (better direction)'); put(f'len_tpr_{s}', f3(r['len_tpr1']), 'Sec.5', 'length_r8 TPR@1% of length alone')
        for k, tg in TGL.items():
            put(f'len_strat_{tg}_{s}', f3(r[f'strat_{k}']), 'Sec.5', 'length_r8 TPR@1% with length-bin thresholds'); put(f'len_rew_{tg}_{s}', f3(r[f'rew_{k}']), 'Sec.5', 'length_r8 length-reweighted TPR@1%')
            put(f'len_rho_{tg}_{s}', '%.2f' % r['rho_len_clean'][k], 'Sec.5', 'length_r8 Spearman score vs log length, clean items')
    put('len_tpr_macro', f3(LN8['len_tpr1_macro']), 'Sec.5', 'length_r8 macro TPR@1% of length alone'); put('len_auc_macro', f3(LN8['len_auc_macro']), 'Sec.5', 'length_r8 macro AUC of length alone')
    for k, tg in TGL.items():
        put(f'len_strat_{tg}', f3(LN8[f'strat_{k}']), 'Sec.5', 'length_r8 macro TPR@1%, length-bin thresholds'); put(f'len_rew_{tg}', f3(LN8[f'rew_{k}']), 'Sec.5', 'length_r8 macro length-reweighted TPR@1%')
    for pre in ['strat', 'rew']:
        for k in ['bstar', 'pis', 'triview']:
            dd = LN8[f'{pre}_diff_{k}']; ci = LN8[f'{pre}_ci_{k}']
            put(f'len_{pre}_d_{TGL[k]}', ('+' if dd > 0 else '') + f3(dd), 'Sec.5', 'length_r8 TwinTrace minus comparator'); put(f'len_{pre}_ci_{TGL[k]}', f'[{f3(ci[0])}, {f3(ci[1])}]', 'Sec.5', 'length_r8 stratified item bootstrap 95% CI')
if (ROOT / 'results/r8/lencond_r8.json').exists():   # round 8d: clean-only length-conditional standardisation (dev; ho7 dagger)
    LC8 = json.load(open(ROOT / 'results/r8/lencond_r8.json'))
    for K, r in LC8.items():
        k = K.lower()
        put(f'lc_dev_{k}', f3(r['dev18']['macro_tpr1']), 'Sec.5', 'lencond_r8 dev18 macro TPR@1%'); put(f'lc_devw_{k}', f3(r['dev18']['min_tpr1']), 'Sec.5', 'lencond_r8 dev18 worst group')
        put(f'lc_ho7_{k}', f3(r['ho7']['macro_tpr1']), 'Sec.5', 'lencond_r8 ho7 macro TPR@1% (dagger)'); put(f'lc_ho7w_{k}', f3(r['ho7']['min_tpr1']), 'Sec.5', 'lencond_r8 ho7 worst source (dagger)')
        for L, v in r['dil_lc'].items():
            put(f'lc_fpr_{L}_{k}', pct(v['fpr']) + '\\%', 'Sec.5', 'lencond_r8 padded clean FPR at the unpadded threshold'); put(f'lc_tpr_{L}_{k}', f3(v['tpr']), 'Sec.5', 'lencond_r8 padded TPR at that threshold')
            put(f'lc_lm_{L}_{k}', f3(v['tpr_lm']), 'Sec.5', 'lencond_r8 length-matched TPR@1%')
if (ROOT / 'results/r8/official_at_check.json').exists():   # round 8e: official Attention Tracker code vs our reimplementation (dev items)
    OA8 = json.load(open(ROOT / 'results/r8/official_at_check.json'))
    for s, tg in [('synth_test', 'syn'), ('agentdojo', 'ad')]:
        r = OA8[s]
        put(f'oat_pear_{tg}', f3(r['pearson']), 'Supp', 'official_at_check Pearson official vs ours'); put(f'oat_spear_{tg}', f3(r['spearman']), 'Supp', 'official_at_check Spearman')
        put(f'oat_mad_{tg}', f3(r['mean_abs_diff']), 'Supp', 'official_at_check mean |focus difference|'); put(f'oat_n_{tg}', str(r['n']), 'Supp', 'official_at_check items')
        put(f'oat_aucoff_{tg}', f3(r['auc_official']), 'Supp', 'official_at_check AUC official'); put(f'oat_aucours_{tg}', f3(r['auc_ours']), 'Supp', 'official_at_check AUC ours')
