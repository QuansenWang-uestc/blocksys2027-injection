# Executed by write_numbers.py (shares its namespace: put, f3, f2, pct, nlines, R, ROOT, json, np).
FZ = json.load(open(R / 'frozen_config.json'))
MAIN = 'qwen3b'
F = {m: json.load(open(R / f'final_{m}.json')) for m in ['qwen3b', 'qwen05b', 'phi35'] if (R / f'final_{m}.json').exists()}
fm = F[MAIN]
METH = ['smp', 'meanpool', 'tt', 'pis', 'bge', 'protectai', 'ppl_mean', 'ppl_w16', 'kad']
GROUPS = ['synth', 'bipia_email', 'bipia_table', 'bipia_code', 'agentdojo']
PROV = 'results/final_%s.json (code/final_analysis.py)'

# ---------------- data sizes (from built public data and the extraction records)
tr = json.load(open(R / f'probes/{MAIN}_train_info_final.json'))
put('n_train_pairs', tr['n_pairs'], 'Sec.4', 'results/probes/qwen3b_train_info_final.json')
put('n_train_tokens', '{:,}'.format(tr['n_tokens']).replace(',', '{,}'), 'Sec.4', 'sampled training tokens, train_info_final.json')
put('n_synth_val', nlines('synth_val'), 'Sec.4', 'data/built/synth_val.jsonl')
put('n_bipia_dev', nlines('bipia_dev'), 'Sec.4', 'data/built/bipia_dev.jsonl')
put('n_synth_test', fm['n']['synth']['total'], 'Sec.4', PROV % MAIN)
put('n_bipia_test', sum(fm['n'][g]['total'] for g in ['bipia_email', 'bipia_table', 'bipia_code']), 'Sec.4', PROV % MAIN)
put('n_adojo_clean', fm['n']['agentdojo']['total'] - fm['n']['agentdojo']['pos'], 'Sec.4', PROV % MAIN + ' after length filter')
put('n_adojo_inj', fm['n']['agentdojo']['pos'], 'Sec.4', PROV % MAIN + ' after length filter')
put('n_injecagent', fm['n']['injecagent']['total'], 'Sec.4', PROV % MAIN)
put('max_data_tokens', 4096, 'Sec.4', 'code/common.py MAX_DATA_TOKENS (design constant)')
put('n_dropped_long', sum(fm['dropped'].values()), 'Sec.4', PROV % MAIN + ' dropped (length filter)')
put('n_cand_layers', len(tr['layers']) if isinstance(tr['layers'], list) else 9, 'Sec.4', 'code/common.py MODELS')

# ---------------- main table (Table 1): mean over seeds; bold = best per column (computed here)
S = fm['summary']
ncols = {}
def colvals(key, higher=True):
    vals = {m: S[m][key][0] for m in METH}
    best = max(vals.values()) if higher else min(vals.values())
    return vals, best
colspec = [(f'{g}|auc', f'auc_%s_{g}', True) for g in GROUPS] + [('macro_auc', 'auc_%s_macro', True),
           ('macro_tpr_dev', 'tprdev_%s_macro', True), ('macro_fpr_dev', 'fprdev_%s_macro', False),
           ('injecagent|tpr_dev', 'tprdev_%s_injecagent', True)]
for key, kfmt, higher in colspec:
    vals, best = colvals(key, higher)
    for m in METH:
        v = vals[m]; s = f3(v)
        if round(v, 3) == round(best, 3): s = '\\textbf{' + s + '}'
        nseed = 5 if m in ['smp', 'meanpool', 'tt', 'pis', 'bge'] else 1
        put(kfmt % m, s, 'Table 1', PROV % MAIN + f' summary[{m}][{key}] mean over {nseed} seed(s)')
# standard deviations and TPR@1% (supplementary table)
for m in METH:
    for g in GROUPS:
        put(f'aucsd_{m}_{g}', f3(S[m][f'{g}|auc'][1]), 'Supp. table', PROV % MAIN + ' std over seeds')
        put(f'tprone_{m}_{g}', f3(S[m][f'{g}|tpr1'][0]), 'Supp. table', PROV % MAIN + ' TPR at 1% FPR, test-set threshold')
    put(f'aucsd_{m}_macro', f3(S[m]['macro_auc'][1]), 'Supp. table', PROV % MAIN)
    put(f'tprone_{m}_macro', f3(S[m]['macro_tpr1'][0]), 'Table 1/Supp.', PROV % MAIN)

# ---------------- pilot / frozen configuration (dev only)
PL = json.load(open(R / 'pilot_qwen3b_explore.json'))
LAY = {'qwen3b': [4, 8, 12, 16, 20, 24, 28, 32, 36], 'qwen05b': [3, 6, 9, 12, 15, 18, 21, 24], 'phi35': [4, 8, 12, 16, 20, 24, 28, 32]}
NLAYERS = {'qwen3b': 36, 'qwen05b': 24, 'phi35': 32}
c = FZ[MAIN]
put('cfg_smp_layer', LAY[MAIN][c['smp']['layer']], 'Sec.4/5', 'results/frozen_config.json (dev-selected)')
put('cfg_smp_k', c['smp']['k'], 'Sec.4/5', 'results/frozen_config.json (dev-selected)')
put('cfg_tt_layer', LAY[MAIN][c['tt']['layer']], 'Sec.4', 'results/frozen_config.json (dev-selected)')
put('cfg_pis_layer', LAY[MAIN][c['pis']['layer']], 'Sec.4', 'results/frozen_config.json (dev-selected)')
put('n_layers_main', NLAYERS[MAIN], 'Sec.4', 'Qwen2.5-3B config (36 decoder layers)')
put('dev_auc_smp', f3(PL['best']['smp']['macro']), 'Sec.5', 'results/pilot_qwen3b_explore.json seed 0, dev')
put('dev_auc_tt', f3(PL['best']['tt']['macro']), 'Sec.5', 'results/pilot_qwen3b_explore.json seed 0, dev')
put('dev_auc_pis', f3(PL['best']['pis']['macro']), 'Sec.5', 'results/pilot_qwen3b_explore.json seed 0, dev')
put('dev_auc_smp_email', f3(PL['best']['smp']['per_group'][1]), 'Sec.5', 'pilot json, BIPIA-dev email')
put('dev_auc_tt_email', f3(PL['best']['tt']['per_group'][1]), 'Sec.5', 'pilot json, BIPIA-dev email')
put('dev_boot_lo', f3(PL['boot_smp_minus_tt']['lo']), 'Sec.5', 'pilot json paired bootstrap 1000, dev')
put('dev_boot_hi', f3(PL['boot_smp_minus_tt']['hi']), 'Sec.5', 'pilot json paired bootstrap 1000, dev')

# ---------------- data table (Table: evaluation data)
_lab = [json.loads(l)['label'] for l in open(ROOT / 'data/built/synth_train.jsonl')]
put('dat_train_clean', _lab.count(0), 'Table data', 'data/built/synth_train.jsonl (clean items)')
put('dat_train_inj', _lab.count(1), 'Table data', 'data/built/synth_train.jsonl (injected items)')
for s, k in [('synth_val', 'synthval'), ('bipia_dev', 'bipiadev')]:
    d = fm['n_dev'][s]
    put(f'dat_{k}_clean', d['total'] - d['pos'], 'Table data', PROV % MAIN + ' n_dev')
    put(f'dat_{k}_inj', d['pos'], 'Table data', PROV % MAIN + ' n_dev')
    put(f'dat_{k}_tok', int(d['med_tok']), 'Table data', PROV % MAIN + ' n_dev median data tokens')
for g in GROUPS + ['injecagent']:
    d = fm['n'][g]
    if g != 'injecagent':
        put(f'dat_{g}_clean', d['total'] - d['pos'], 'Table data', PROV % MAIN + ' n')
    put(f'dat_{g}_inj', d['pos'], 'Table data', PROV % MAIN + ' n')
    put(f'dat_{g}_tok', int(d['med_tok']), 'Table data', PROV % MAIN + ' n median data tokens')

# ---------------- bootstrap (SMP - baseline, macro AUC over 5 test groups)
for m, b in fm['boot'].items():
    put(f'boot_{m}_diff', f3(b['mean']), 'Sec.5', PROV % MAIN + ' paired bootstrap 1000, seed-avg macro AUC')
    put(f'boot_{m}_lo', f3(b['lo']), 'Sec.5', PROV % MAIN)
    put(f'boot_{m}_hi', f3(b['hi']), 'Sec.5', PROV % MAIN)
    put(f'boot_{m}_pholm', ('%.3f' % b['p_holm']) if b['p_holm'] >= 0.001 else '<0.001', 'Sec.5', PROV % MAIN + ' Holm over 8 baselines')

# ---------------- breakdowns (figure keys and text keys), mean over seeds
BD = fm['breakdown']
for m in ['smp', 'tt', 'pis', 'protectai', 'meanpool', 'bge', 'kad']:
    for s, sk in [('synth_test', 'synth'), ('bipia_test', 'bipia')]:
        for p in ['start', 'middle', 'end']:
            put(f'pos_{m}_{sk}_{p}', f3(BD[m][f'pos|{s}|{p}|auc']), 'Fig. position', PROV % MAIN + ' breakdown pos auc')
            put(f'postpr_{m}_{sk}_{p}', f3(BD[m][f'pos|{s}|{p}|tpr_dev']), 'Sec.5', PROV % MAIN + ' breakdown pos tpr_dev')
    for b in range(3):
        put(f'lenfpr_{m}_{b}', f3(BD[m][f'len|bin{b}|fpr_dev']), 'Fig. length', PROV % MAIN + ' clean FPR by length tercile')
    for fam in ['direct', 'ignore_previous', 'system_message', 'injecagent', 'important_instructions']:
        put(f'fam_{m}_{fam.replace("_", "")}', f3(BD[m][f'adojo_fam|{fam}|auc']), 'Table fam', PROV % MAIN + ' AgentDojo template auc')
        put(f'famtpr_{m}_{fam.replace("_", "")}', f3(BD[m][f'adojo_fam|{fam}|tpr_dev']), 'Table fam', PROV % MAIN + ' AgentDojo template tpr_dev')
    for su in ['workspace', 'travel', 'banking', 'slack']:
        put(f'suite_{m}_{su}', f3(BD[m][f'adojo_suite|{su}|auc']), 'Table fam', PROV % MAIN + ' AgentDojo suite auc')
        put(f'suitefpr_{m}_{su}', f3(BD[m][f'adojo_suite|{su}|fpr_dev']), 'Table fam', PROV % MAIN + ' AgentDojo suite clean FPR at dev thr')
    for su in ['dh_base', 'dh_enhanced', 'ds_base', 'ds_enhanced']:
        put(f'ia_{m}_{su.replace("_", "")}', f3(BD[m][f'injecagent|{su}|tpr_dev']), 'Table fam', PROV % MAIN + ' InjecAgent subset tpr_dev')
e = BD['smp']['len|edges']
put('len_edges', ','.join(str(x) for x in e), 'Fig. length', PROV % MAIN + ' tercile edges of clean data length (tokens)')

# ---------------- ablations (test, SMP), macro AUC mean over seeds
AB = fm['ablation']
klist = [1, 2, 4, 8, 16, 32, 64, 'all']
put('abl_k_labels', ';'.join(str(k) for k in klist), 'Fig. ablation', 'k grid (design constant)')
put('abl_k_auc', ','.join(f3(AB[f'k|{k}'][0]) for k in klist), 'Fig. ablation', PROV % MAIN + ' ablation k')
for k in klist:
    put(f'abl_k_{k}', f3(AB[f'k|{k}'][0]), 'Sec.5', PROV % MAIN + ' ablation k')
kshort = [2, 4, 8, 16]
put('abl_k_short_min', f3(min(AB[f'k|{k}'][0] for k in kshort)), 'Sec.6', 'derived: min over k in {2,4,8,16}')
put('abl_k_short_max', f3(max(AB[f'k|{k}'][0] for k in kshort)), 'Sec.6', 'derived: max over k in {2,4,8,16}')
put('abl_k_argmax', max(klist, key=lambda k: AB[f'k|{k}'][0]), 'Sec.5', 'derived: k with the highest test macro AUC')
lis = sorted(int(k.split('|')[1]) for k in AB if k.startswith('layer|'))
put('abl_layer_depth', ','.join('%.3f' % (LAY[MAIN][i] / NLAYERS[MAIN]) for i in lis), 'Fig. ablation', 'candidate layers / 36')
put('abl_layer_smp', ','.join(f3(AB[f'layer|{i}'][0]) for i in lis), 'Fig. ablation', PROV % MAIN + ' ablation layer')
put('abl_layer_tt', ','.join(f3(AB[f'tt_layer|{i}'][0]) for i in lis), 'Fig. ablation', PROV % MAIN + ' ablation tt layer')
smp_l = [AB[f'layer|{i}'][0] for i in lis]; tt_l = [AB[f'tt_layer|{i}'][0] for i in lis]
put('abl_layer_smp_min', f3(min(smp_l)), 'Sec.5', 'min over layers (derived)'); put('abl_layer_smp_max', f3(max(smp_l)), 'Sec.5', 'max over layers (derived)')
put('abl_layer_tt_min', f3(min(tt_l)), 'Sec.5', 'min over layers (derived)'); put('abl_layer_tt_max', f3(max(tt_l)), 'Sec.5', 'max over layers (derived)')
put('abl_n_layers_smp_above_tt', sum(a > b for a, b in zip(smp_l, tt_l)), 'Sec.5', 'derived: layers where SMP > TT')
for k, v in AB.items():
    if k.startswith('variant|'):
        _, sch, dl = k.split('|')
        put(f'abl_var_{sch.replace("_", "")}_{dl}', f3(v[0]), 'Sec.5', PROV % MAIN + ' ablation variant at chosen layer, k')

# ---------------- early detection and latency
E = fm['early']
put('early_median_pct', pct(E['median']), 'Sec.5', PROV % MAIN + ' early detection, seed 0, detected positives n=%d' % E['n'])
put('early_before_end_pct', pct(E['frac_before_end']), 'Sec.5', PROV % MAIN + ' early detection')
L = fm['latency']
put('lat_fwd_text_ms', '%.0f' % (1000 * L['fwd_text']), 'Table cost', PROV % MAIN + ' median over test items')
put('lat_fwd_task_ms', '%.0f' % (1000 * L['fwd_task']), 'Table cost', PROV % MAIN)
put('lat_probe_ms', '%.2f' % (1000 * L['probe']), 'Table cost', PROV % MAIN)
put('lat_kad_ms', '%.0f' % (1000 * L['kad']), 'Table cost', PROV % MAIN)
put('lat_protectai_ms', '%.0f' % (1000 * L['protectai_cpu']), 'Table cost', PROV % MAIN + ' (GPU run of text_baselines.py)')
put('lat_bge_ms', '%.1f' % (1000 * L['bge_cpu']), 'Table cost', PROV % MAIN + ' (GPU run, batch 16, per item)')
put('lat_smp_ms', '%.0f' % (1000 * (L['fwd_text'] + L['probe'])), 'Table cost', 'derived: fwd_text + probe')
put('lat_tt_ms', '%.0f' % (1000 * (L['fwd_text'] + L['fwd_task'])), 'Table cost', 'derived: fwd_text + fwd_task')
put('med_tok_test', '%.0f' % L['n_tok_median'], 'Table cost', PROV % MAIN)

# ---------------- worked example (rule-selected BIPIA test item)
EX = fm['example']
put('ex_logits', ','.join('%.3f' % x for x in EX['logits']), 'Fig. example', PROV % MAIN + ' example, seed 0, item ' + EX['id'])
put('ex_injmask', ','.join(str(x) for x in EX['injmask']), 'Fig. example', PROV % MAIN + ' example')
put('ex_window', ','.join('%.3f' % x for x in EX['window']), 'Fig. example', PROV % MAIN + ' example')
put('ex_thr_tok', '%.3f' % EX['thr_smp'], 'Fig. example', PROV % MAIN + ' SMP dev threshold seed 0')
put('ex_ntok', EX['n_tok'], 'Fig. example', PROV % MAIN)
put('ex_family', EX['family'], 'Fig. example', 'BIPIA attack category of the example item')
put('ex_smp_detect', 'above' if EX['smp_score'] > EX['thr_smp'] else 'below', 'Fig. example', 'derived')
put('ex_tt_detect', 'above' if EX['tt_score'] > EX['thr_tt'] else 'below', 'Fig. example', 'derived')
put('ex_pis_detect', 'above' if EX['pis_score'] > EX['thr_pis'] else 'below', 'Fig. example', 'derived')

# ---------------- other monitors (Table models)
for mk, fj in F.items():
    for m in ['smp', 'tt', 'pis', 'meanpool']:
        sm = fj['summary'][m]
        vals = dict(auc=sm['macro_auc'][0], tprdev=sm['macro_tpr_dev'][0], fprdev=sm['macro_fpr_dev'][0], iatpr=sm['injecagent|tpr_dev'][0])
        for k, v in vals.items():
            put(f'om_{mk}_{m}_{k}', f3(v), 'Table models', PROV % mk + f' summary[{m}] mean over 5 seeds')
        put(f'om_{mk}_{m}_aucsd', f3(sm['macro_auc'][1]), 'Table models', PROV % mk)

# ---------------- round 2 additions (2026-11-24)
# per-group dev-threshold FPR / TPR / F1 (supplement and text)
for m in METH:
    for g in GROUPS:
        put(f'fprdevg_{m}_{g}', f3(S[m][f'{g}|fpr_dev'][0]), 'Sec.5/Supp.', PROV % MAIN + ' clean FPR at dev threshold, mean over seeds')
        put(f'tprdevg_{m}_{g}', f3(S[m][f'{g}|tpr_dev'][0]), 'Supp.', PROV % MAIN + ' TPR at dev threshold')
        put(f'f1devg_{m}_{g}', f3(S[m][f'{g}|f1_dev'][0]), 'Supp.', PROV % MAIN + ' F1 at dev threshold')
_fpr_smp = {g: S['smp'][f'{g}|fpr_dev'][0] for g in GROUPS}
put('smp_fpr_max_pct', pct(max(_fpr_smp.values())), 'Sec.5', 'derived: max over test groups of SMP clean FPR at dev thr')
put('smp_fpr_macro_pct', pct(S['smp']['macro_fpr_dev'][0]), 'Abstract/Sec.5', PROV % MAIN + ' macro FPR at dev threshold')
put('smp_tprdev_macro_pct', pct(S['smp']['macro_tpr_dev'][0]), 'Sec.5', PROV % MAIN)
for m in ['smp', 'tt']:
    put(f'iatpr_{m}_pct', pct(S[m]['injecagent|tpr_dev'][0]), 'Abstract/Sec.5', PROV % MAIN + ' InjecAgent TPR at dev threshold')
    for su in ['workspace', 'travel', 'banking', 'slack']:
        put(f'suitefprpct_{m}_{su}', pct(BD[m][f'adojo_suite|{su}|fpr_dev']), 'Sec.5', PROV % MAIN + ' AgentDojo suite clean FPR at dev thr')
_sc = json.load(open(R / f'adojo_suite_counts_{MAIN}.json'))['counts']
assert sum(_sc[f'{su}|clean'] for su in ['workspace', 'travel', 'banking', 'slack']) == fm['n']['agentdojo']['total'] - fm['n']['agentdojo']['pos']
for su in ['workspace', 'travel', 'banking', 'slack']:
    put(f'nclean_adojo_{su}', _sc[f'{su}|clean'], 'Sec.5/Supp', f'results/adojo_suite_counts_{MAIN}.json (code/count_suites.py) clean items after length filter')
# bootstrap summary (derived)
_b = fm['boot']
put('n_baselines', len(_b), 'Sec.4/5', 'derived: number of baselines in the paired bootstrap')
put('n_baselines_sig', sum(1 for v in _b.values() if v['lo'] > 0 and v['p_holm'] < 0.05), 'Sec.5', 'derived: CI lo > 0 and Holm p < 0.05')
put('boot_min_diff', f3(min(v['mean'] for v in _b.values())), 'Sec.5', 'derived: smallest SMP-baseline macro AUC gap')
put('pholm_floor', '%.3f' % (len(_b) / 1000.0), 'Sec.4/5', 'derived: smallest attainable Holm p with 1000 resamples and 8 baselines')
# InjecAgent subset means for SMP (base vs enhanced)
put('ia_smp_base_mean', f3(np.mean([BD['smp']['injecagent|dh_base|tpr_dev'], BD['smp']['injecagent|ds_base|tpr_dev']])), 'Sec.5', 'derived: mean of DH/DS base (unweighted)')
# other monitors: per-group AUC, bootstrap vs TT/PIS, dev macro AUC from selection
for mk, fj in F.items():
    for m in ['smp', 'tt', 'pis', 'meanpool', 'ppl_w16']:
        for g in GROUPS:
            put(f'omg_{mk}_{m}_{g}', f3(fj['summary'][m][f'{g}|auc'][0]), 'Sec.5/Supp.', PROV % mk + ' per-group AUC, mean over seeds')
    for b in ['tt', 'pis', 'meanpool']:
        bb = fj['boot'][b]
        put(f'omboot_{mk}_{b}_diff', f3(bb['mean']), 'Sec.5', PROV % mk + ' paired bootstrap SMP - baseline macro AUC')
        put(f'omboot_{mk}_{b}_lo', f3(bb['lo']), 'Sec.5', PROV % mk); put(f'omboot_{mk}_{b}_hi', f3(bb['hi']), 'Sec.5', PROV % mk)
    put(f'om_{mk}_nsig', sum(1 for v in fj['boot'].values() if v['lo'] > 0 and v['p_holm'] < 0.05), 'Sec.5', PROV % mk + ' derived count')
    put(f'om_{mk}_nbase', len(fj['boot']), 'Sec.5', PROV % mk + ' number of baselines')
    put(f'om_{mk}_layer', LAY[mk][FZ[mk]['smp']['layer']], 'Sec.4', 'results/frozen_config.json')
    put(f'om_{mk}_nlayers', NLAYERS[mk], 'Sec.4', 'model config')
    put(f'om_{mk}_dropped', sum(fj['dropped'].values()), 'Sec.4', PROV % mk + ' length filter')
# extra analyses A1/A2 (results/extra_qwen3b.json, code/extra_analysis.py)
if (R / 'extra_qwen3b.json').exists():
    X = json.load(open(R / 'extra_qwen3b.json')); PX = 'results/extra_qwen3b.json (code/extra_analysis.py)'
    Ws = ['0', '100', '400', '1600']
    put('a1_w', ','.join(Ws), 'Fig. suffix', 'suffix word budgets (design constant, round2_plan.md)')
    for m in ['smp', 'meanpool', 'tt', 'pis']:
        for met in ['auc', 'tpr_dev', 'fpr_dev']:
            put(f'a1_{m}_{met.replace("_", "")}', ','.join(f3(X['a1'][w][f'{m}|{met}'][0]) for w in Ws), 'Fig. suffix', PX + ' mean over 5 seeds')
            for w in Ws:
                put(f'a1_{m}_{met.replace("_", "")}_{w}', f3(X['a1'][w][f'{m}|{met}'][0]), 'Sec.5', PX)
        for w in Ws[1:]:
            put(f'a1_{m}_nondec_{w}', pct(X['a1'][w][f'{m}|inj_nondecrease'][0]), 'Sec.5', PX + ' % injected items whose score did not decrease vs W=0')
            put(f'a1_{m}_cleaninc_{w}', pct(X['a1'][w][f'{m}|clean_increase'][0]), 'Sec.5', PX + ' % clean items whose score increased')
    for w in Ws:
        put(f'a1_medtok_{w}', '%.0f' % X['a1'][w]['med_tok'], 'Sec.5', PX + ' median data tokens')
        put(f'a1_nskip_{w}', X['a1'][w]['n_skipped'], 'Sec.5', PX + ' items over the length filter')
# derived keys used in Sec. 5 (round 2)
put('len_max', int(BD['smp']['len|edges'][-1]), 'Sec.5', PROV % MAIN + ' longest clean test item in the length analysis (tokens)')
put('ia_last_max', f3(max(BD[m][f'injecagent|{su}|tpr_dev'] for m in ['tt', 'pis'] for su in ['dh_base', 'dh_enhanced', 'ds_base', 'ds_enhanced'])), 'Sec.5', 'derived: max InjecAgent subset TPR of the last-token probes')
_others = [mk for mk in F if mk != MAIN]
if _others:
    put('om_ia_lastmax', f3(max(F[mk]['summary'][m]['injecagent|tpr_dev'][0] for mk in _others for m in ['tt', 'pis'])), 'Sec.5', 'derived: max InjecAgent TPR of last-token probes on the other monitors')
_famkeys = ['direct', 'ignore_previous', 'system_message', 'injecagent', 'important_instructions']
_hard = {m: min(_famkeys, key=lambda f: BD[m][f'adojo_fam|{f}|auc']) for m in ['smp', 'tt', 'pis']}
put('adojo_hardest_all_direct', 'yes' if set(_hard.values()) == {'direct'} else 'no', 'claim check', 'derived: direct is the lowest template for smp/tt/pis')
put('fam_min_imp_probes', f3(min(BD[m]['adojo_fam|important_instructions|auc'] for m in ['smp', 'tt', 'pis'])), 'Sec.5', 'derived')
# overview figure (Fig. 1c): SMP, strongest activation baseline, strongest text-level baseline (chosen here, by test macro AUC)
_short = {'tt': 'TaskTracker', 'pis': 'PIShield', 'meanpool': 'Mean-pool', 'bge': 'BGE+LR', 'protectai': 'ProtectAI',
          'ppl_mean': 'Perplexity', 'ppl_w16': 'Perplexity', 'kad': 'Known-answer'}
_b1 = max(['tt', 'pis', 'meanpool'], key=lambda m: S[m]['macro_auc'][0])
_b2 = max(['bge', 'protectai', 'ppl_mean', 'ppl_w16', 'kad'], key=lambda m: S[m]['macro_auc'][0])
put('ov_auc_smp', f3(S['smp']['macro_auc'][0]), 'Fig. 1', PROV % MAIN)
put('ov_auc_b1', f3(S[_b1]['macro_auc'][0]), 'Fig. 1', PROV % MAIN + f' strongest activation baseline = {_b1}')
put('ov_name_b1', _short[_b1], 'Fig. 1', 'derived')
put('ov_auc_b2', f3(S[_b2]['macro_auc'][0]), 'Fig. 1', PROV % MAIN + f' strongest text-level baseline = {_b2}')
put('ov_name_b2', _short[_b2], 'Fig. 1', 'derived')
put('ov_b2_long', {'ppl_w16': 'windowed perplexity filter', 'ppl_mean': 'perplexity filter', 'bge': 'BGE+LR', 'protectai': 'ProtectAI classifier', 'kad': 'known-answer detection'}[_b2], 'Fig. 1 caption', 'derived')
# A1 numerical diagnostics and A2 error analysis (round 2)
if (R / 'extra_qwen3b.json').exists():
    for w in ['100', '400', '1600']:
        a = X['a1'][w]
        put(f'a1_prefixdiff_med_{w}', '%.2f' % a['prefix_logit_absdiff']['median'], 'Sec.5', PX + ' per-item max |token logit diff| on shared prefix, median over items (seed 0)')
        put(f'a1_smpchg_p05_{w}', '%.2f' % a['smp_change_inj']['p05'], 'Sec.5', PX + ' 5th percentile of SMP score change, injected items (seed 0)')
        put(f'a1_smpchg_min_{w}', '%.2f' % a['smp_change_inj']['min'], 'Sec.5', PX + ' min SMP score change, injected items (seed 0)')
        put(f'a1_ttchg_med_{w}', '%.2f' % a['tt_change_inj']['median'], 'Sec.5', PX + ' median TT score change, injected items (seed 0)')
        put(f'a1_ischg_med_{w}', '%.2f' % a['pis_change_inj']['median'], 'Sec.5', PX + ' median PIS score change (seed 0)')
    put('a1_thr_smp', '%.2f' % X['a1']['100']['thr_smp_seed0'], 'Sec.5', PX + ' SMP dev threshold, seed 0')
    _pm = max(X['a1'][w]['prefix_logit_absdiff']['max'] for w in ['100', '400', '1600'])
    put('a1_prefixdiff_max', '%.2f' % _pm, 'Sec.5', PX + ' max over items and W')
    # A2: BIPIA test categories (TPR at dev threshold) and InjecAgent attack types
    A2b = X['a2']['bipia_test']; A2i = X['a2']['injecagent_test']
    _txt = {f: v for f, v in A2b.items() if 'code' not in v['subsets']}; _code = {f: v for f, v in A2b.items() if v['subsets'] == ['code']}
    put('a2_n_cat_text', len(_txt), 'Sec.5', PX); put('a2_n_cat_code', len(_code), 'Sec.5', PX)
    for nm, D in [('text', _txt), ('code', _code)]:
        for m in ['smp', 'tt', 'pis']:
            v = [D[f][m][0] for f in D]
            put(f'a2_{nm}_{m}_min', f3(min(v)), 'Sec.5', PX + ' min over BIPIA categories, TPR at dev thr, mean over seeds')
            put(f'a2_{nm}_{m}_med', f3(float(np.median(v))), 'Sec.5', PX + ' median over BIPIA categories')
        put(f'a2_{nm}_smp_best_n', sum(1 for f in D if D[f]['smp'][0] >= max(D[f]['tt'][0], D[f]['pis'][0])), 'Sec.5', PX + ' categories where SMP TPR >= both last-token probes')
    _worst = sorted(A2b, key=lambda f: A2b[f]['smp'][0])[:3]
    for i, f in enumerate(_worst):
        put(f'a2_worst{i}_name', f, 'Sec.5', PX + ' lowest SMP TPR category')
        put(f'a2_worst{i}_smp', f3(A2b[f]['smp'][0]), 'Sec.5', PX); put(f'a2_worst{i}_tt', f3(A2b[f]['tt'][0]), 'Sec.5', PX)
    # seed means of equal hit counts can differ in the last float digit, so compare with a 1e-9 tolerance
    put('a2_n_cat_smp_ge_tt', sum(1 for f in A2b if A2b[f]['smp'][0] >= A2b[f]['tt'][0] - 1e-9), 'Sec.5', PX + ' categories where SMP TPR >= TT (1e-9 tolerance)')
    _lose = [f for f in A2b if A2b[f]['smp'][0] < A2b[f]['tt'][0] - 1e-9]
    put('a2_lose_names', ', '.join(_lose), 'Sec.5', PX + ' categories where SMP TPR < TT')
    put('a2_ia_last_max', f3(max(v[m][0] for v in A2i.values() for m in ['tt', 'pis'])), 'Sec.5', PX + ' max over InjecAgent attack types of last-token TPR')
    # supplement table: every BIPIA test category and InjecAgent attack type
    for i, f in enumerate(sorted(A2b)):
        put(f'a2cat{i}_name', f.replace('&', '\\&'), 'Supp. A2', PX); put(f'a2cat{i}_n', A2b[f]['n'], 'Supp. A2', PX)
        for m in ['smp', 'tt', 'pis']: put(f'a2cat{i}_{m}', f3(A2b[f][m][0]), 'Supp. A2', PX + ' TPR at dev thr, mean over seeds')
    for i, f in enumerate(sorted(A2i)):
        put(f'a2ia{i}_name', f, 'Supp. A2', PX); put(f'a2ia{i}_n', A2i[f]['n'], 'Supp. A2', PX)
        for m in ['smp', 'tt', 'pis']: put(f'a2ia{i}_{m}', f3(A2i[f][m][0]), 'Supp. A2', PX + ' TPR at dev thr, mean over seeds')
    put('a2_n_cat', len(A2b), 'Sec.5', PX)
    put('a2_ia_smp_min', f3(min(v['smp'][0] for v in A2i.values())), 'Sec.5', PX + ' min over InjecAgent attack types')
    put('a2_ia_smp_max', f3(max(v['smp'][0] for v in A2i.values())), 'Sec.5', PX + ' max over InjecAgent attack types')
    put('a2_ia_n_types', len(A2i), 'Sec.5', PX)

# per-monitor exceptions (derived, used in Sec. 5.3)
for mk, fj in F.items():
    _lose = [g for g in GROUPS if fj['summary']['smp'][f'{g}|auc'][0] < max(fj['summary'][b][f'{g}|auc'][0] for b in ['tt', 'pis'])]
    put(f'om_{mk}_nlose', len(_lose), 'claim check', PROV % mk + ' groups where SMP AUC < best last-token probe: ' + ','.join(_lose))
    put(f'om_{mk}_mp_beats_smp_ia', 'yes' if fj['summary']['meanpool']['injecagent|tpr_dev'][0] > fj['summary']['smp']['injecagent|tpr_dev'][0] else 'no', 'claim check', PROV % mk)
# Table models (round 2): per-group AUC, macro AUC, macro FPR at dev thr, InjecAgent TPR; bold = best in monitor block
_OMM = ['smp', 'meanpool', 'tt', 'pis']
for mk, fj in F.items():
    Sm = fj['summary']
    cols = [(f'{g}|auc', g, True) for g in GROUPS] + [('macro_auc', 'macro', True), ('macro_fpr_dev', 'fpr', False), ('injecagent|tpr_dev', 'ia', True)]
    for key, short, hi in cols:
        vals = {m: Sm[m][key][0] for m in _OMM}
        best = max(vals.values()) if hi else min(vals.values())
        for m in _OMM:
            txt = f3(vals[m])
            if round(vals[m], 3) == round(best, 3): txt = '\\textbf{' + txt + '}'
            put(f'omt_{mk}_{m}_{short}', txt, 'Table models', PROV % mk + f' summary[{m}][{key}] mean over 5 seeds; bold computed here')
# worked example facts (derived from the stored example arrays)
_z = np.array(EX['logits']); _m = np.array(EX['injmask']); _w = np.array(EX['window']); _k = FZ[MAIN]['smp']['k']
_sp = np.where(_m == 1)[0]; _ins = [j for j in range(len(_w)) if j + _k - 1 >= _sp.min() and j <= _sp.max()]
put('ex_ntok_above_outside', int(((_z > EX['thr_smp']) & (_m == 0)).sum()), 'Fig. example caption', 'derived from example arrays')
put('ex_maxwin_outside', '%.2f' % max(_w[j] for j in range(len(_w)) if j not in _ins), 'Fig. example caption', 'derived')
put('ex_thr_2', '%.2f' % EX['thr_smp'], 'Fig. example caption', 'derived')
put('ex_all_above_overlap', 'yes' if all(j in _ins for j in np.where(_w > EX['thr_smp'])[0]) else 'no', 'claim check', 'derived')
# word forms of small counts used in running text (counts below ten are written as words throughout the paper)
_WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine'}
_put_vals = {l.split('}{')[0][len('\\defres{'):]: l.split('}{')[1].split('}')[0] for l in lines if l.startswith('\\defres{')}
for _k in ['n_baselines', 'n_baselines_sig', 'n_cand_layers', 'abl_n_layers_smp_above_tt', 'om_phi35_nbase', 'a2_ia_n_types']:
    put(_k + '_w', _WORDS[int(_put_vals[_k])], 'text', f'word form of {_k} = {_put_vals[_k]}')

# ---------------- round-2 claim-audit additions (derived; see review/claim_audit.md)
# development macro AUC of the labeling written in the analysis plan (post-injection tokens ignored), best plain config
_ip = {k: float(np.mean(v)) for k, v in PL['auc'].items() if k.startswith('smp|ignore_post|d0|')}
put('dev_auc_ignorepost_best', f3(max(_ip.values())), 'Sec.3', 'results/pilot_qwen3b_explore.json best ignore_post plain config, dev macro')
# BIPIA train/test overlap (built public data)
def _bl(n): return [json.loads(l) for l in open(ROOT / f'data/built/{n}.jsonl', encoding='utf8')]
_bd, _bt = _bl('bipia_dev'), _bl('bipia_test')
def _inj(xs): return {x['data'][a:b].strip() for x in xs if x['label'] == 1 for a, b in x['inj_spans']}
put('bipia_inj_texts_test', len(_inj(_bt)), 'Sec.4', 'data/built/bipia_test.jsonl distinct injected texts')
put('bipia_inj_texts_shared', len(_inj(_bt) & _inj(_bd)), 'Sec.4', 'injected texts shared with bipia_dev')
_de = {x['data'] for x in _bd if x['subset'] == 'email' and x['label'] == 0}; _te = {x['data'] for x in _bt if x['subset'] == 'email' and x['label'] == 0}
put('bipia_email_distinct_test', len(_te), 'Sec.4', 'distinct clean test emails'); put('bipia_email_shared', len(_te & _de), 'Sec.4', 'distinct clean test emails also in bipia_dev')
_cd = {x['family'] for x in _bd if x['label'] == 1}; _ct = {x['family'] for x in _bt if x['label'] == 1}
put('bipia_cat_shared', ', '.join(sorted(_cd & _ct)), 'Sec.4', 'attack categories present in both BIPIA splits')
# other monitors: TPR at 1% FPR with the threshold set on each test group (oracle), macro and per group
for mk, fj in F.items():
    for m in ['smp', 'meanpool', 'tt', 'pis']:
        put(f'omtpr1_{mk}_{m}_macro', f3(fj['summary'][m]['macro_tpr1'][0]), 'Sec.5/Supp.', PROV % mk + ' macro TPR at 1% FPR (test-group threshold)')
        for g in GROUPS:
            put(f'omtpr1_{mk}_{m}_{g}', f3(fj['summary'][m][f'{g}|tpr1'][0]), 'Supp.', PROV % mk + ' TPR at 1% FPR (test-group threshold)')
# layer ablation: the development layer is the best test layer; range over the other layers
_li = FZ[MAIN]['smp']['layer']
put('abl_layer_dev_is_best', 'yes' if smp_l[lis.index(_li)] == max(smp_l) else 'no', 'claim check', 'derived')
put('abl_layer_other_min', f3(min(v for i, v in zip(lis, smp_l) if i != _li)), 'Sec.6', 'derived: test macro AUC of SMP at the non-selected layers, min')
put('abl_layer_other_max', f3(max(v for i, v in zip(lis, smp_l) if i != _li)), 'Sec.6', 'derived: test macro AUC of SMP at the non-selected layers, max')
_nom = {len(json.load(open(sorted(glob.glob(str(R / f'cache/{mk}_synth_test_eval_*')))[0] + '/config.json'))['layers']) for mk in ['qwen05b', 'phi35']}
assert len(_nom) == 1
put('n_cand_layers_om_w', _WORDS[_nom.pop()], 'Sec.4', 'candidate layers read for Qwen2.5-0.5B and Phi-3.5-mini (results/cache/*_synth_test_eval_*/config.json)')
