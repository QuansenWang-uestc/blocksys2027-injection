"""Independent recomputation of the round-3 manuscript numbers (gate). It does NOT import r3_metrics.py, numbers_spec_r3.py,
strata_*.py or appended_text.py. It reads the raw per-item scores (results/r3/allscores/*.pkl, results/r3/gcg/*.jsonl,
results/r3/e2e/summary.json), the public labels (data/built) and, after the confirmatory run, the sealed labels, recomputes
the metrics with scikit-learn, and compares them with every matching key of manuscript/numbers.tex.
Exact keys must match to the printed precision; keys based on random draws (calibration) must match within 0.01.
Output: review/r3/recompute_report.txt"""
import json, pickle, re, glob, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'
NUM = {}
for l in open(ROOT / 'manuscript/numbers.tex'):
    m = re.match(r'\\defres\{([^}]*)\}\{(.*)\}  %', l)
    if m: NUM[m.group(1)] = m.group(2)
def val(s):
    s = re.sub(r'\\textbf\{([^}]*)\}', r'\1', s); s = re.sub(r'\{\\tiny.*', '', s); s = s.replace('\\%', '').replace('{,}', '').replace('$-$', '-')
    try: return float(s)
    except ValueError: return None
TAB = {'triview': 'triview', 'spanfocus': 'spanfocus', 'smp': 'smp', 'deberta_tok_task': 'deberta_tok_task', 'deberta_tok': 'deberta_tok', 'rennervate': 'rennervate',
       'attn_tracker_sayx': 'attn_tracker_sayx', 'attn_tracker': 'attn_tracker', 'tt': 'tt', 'tt_win': 'tt_win128', 'pis': 'pis',
       'pis_win': 'pis_win128', 'meanpool_doc': 'meanpool_doc_L4', 'meanpool_tok': 'meanpool_tok', 'piguard': 'piguard', 'protectai': 'protectai',
       'bge': 'bge', 'ppl_w16': 'ppl_w16', 'ppl_mean': 'ppl_mean', 'kad': 'kad'}
def labels_dev(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/built/{s}.jsonl')}
def labels_sealed(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/sealed/{s}_labels.jsonl')}
def seeds_of(d, m): return sorted(sd for (mm, sd) in d['scores'] if mm == m)
def tpr_at1(y, x):
    c = np.sort(x[y == 0])[::-1]; k = int(np.floor(0.01 * len(c))); t = c[k] if k < len(c) else -np.inf
    return float((x[y == 1] > t).mean())
def clean(x): x = np.asarray(x, float); return np.where(np.isfinite(x), x, np.nanmin(x[np.isfinite(x)]) if np.isfinite(x).any() else 0)

def groups_dev():
    G = {}
    for s in ['synth_test', 'bipia_test', 'agentdojo']:
        d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = labels_dev(s)
        sub = [('synth' if s == 'synth_test' else 'agentdojo' if s == 'agentdojo' else {'email': 'email', 'table': 'table', 'code': 'code'}[L[i]['subset']]) for i in d['ids']]
        for g in set(sub):
            ix = np.array([q == g for q in sub]); G[{'agentdojo': 'adojo'}.get(g, g)] = (d, np.array([L[i]['label'] for i in d['ids']])[ix], ix)
    d1 = pickle.load(open(A / 'injecagent_test.pkl', 'rb')); d2 = pickle.load(open(A / 'injecagent_clean.pkl', 'rb'))
    keys = set(d1['scores']) & set(d2['scores'])
    d = dict(scores={k: np.concatenate([np.asarray(d1['scores'][k]), np.asarray(d2['scores'][k])]) for k in keys})
    y = np.array([1] * len(d1['ids']) + [0] * len(d2['ids']))
    G['injecagent'] = (d, y, np.ones(len(y), bool))
    return G

def groups_ho():
    G = {}
    for s, g in [('ho_sep', 'sep'), ('ho_opi', 'opi'), ('ho_llmail', 'llmail'), ('ho_adojo_live', 'adojolive')]:
        if not (A / f'{s}.pkl').exists(): continue
        d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = labels_sealed(s)
        G[g] = (d, np.array([L[i]['label'] for i in d['ids']]), np.ones(len(d['ids']), bool))
    return G

rows, fails, n_ok = [], [], 0
def check(key, mine, tol=0.0015):
    global n_ok
    if not key.endswith('_t') and key + '_t' in NUM: check(key + '_t', mine, tol)
    if key not in NUM: return
    v = val(NUM[key])
    if v is None: return
    ok = abs(v - mine) <= tol
    rows.append(f'{"OK " if ok else "FAIL"} {key}: paper {v} recomputed {mine:.4f}')
    if ok: n_ok += 1
    else: fails.append(key)

def table(prefix, G):
    for tm, m in TAB.items():
        aucs, tprs = {}, {}
        for g, (d, y, ix) in G.items():
            ss = seeds_of(d, m)
            if not ss: continue
            aucs[g] = np.mean([roc_auc_score(y, clean(d['scores'][(m, sd)])[ix]) for sd in ss])
            tprs[g] = np.mean([tpr_at1(y, clean(d['scores'][(m, sd)])[ix]) for sd in ss])
            check(f'{prefix}auc_{tm}_{g}', aucs[g])
        if len(aucs) == len(G):
            check(f'{prefix}auc_{tm}_macro', np.mean(list(aucs.values()))); check(f'{prefix}tpr1_{tm}_macro', np.mean(list(tprs.values())))
            check(f'{prefix}auc_{tm}_macro_t', np.mean(list(aucs.values()))); check(f'{prefix}tpr1_{tm}_macro_t', np.mean(list(tprs.values())))

table('dev_', groups_dev())
if (ROOT / 'results/r3/confirm.done').exists():
    GH = groups_ho(); table('ho_', GH)
    # conformal n=100 (independent random draws; tolerance 0.01)
    rng = np.random.default_rng(99)
    for tm in ['spanfocus', 'smp', 'attn_tracker_sayx', 'tt']:
        m = TAB[tm]; f, t = [], []
        for g, (d, y, ix) in GH.items():
            c = np.where(y == 0)[0]; p = np.where(y == 1)[0]
            if len(c) <= 110: continue
            ff, tt_ = [], []
            for r in range(400):
                ss = seeds_of(d, m); x = clean(d['scores'][(m, ss[r % len(ss)])])
                perm = rng.permutation(c); th = x[perm[:100]].max(); ff.append((x[perm[100:]] > th).mean()); tt_.append((x[p] > th).mean())
            f.append(np.mean(ff)); t.append(np.mean(tt_))
        check(f'hocal_{tm}_tpr_100', np.mean(t), 0.01); check(f'hocal_{tm}_fpr_100', 100 * np.mean(f), 0.3)
    # B* differences (point estimates are exact differences of seed-averaged macro values) and data counts
    import re as _re
    BST = _re.search(r'^B\* = `([a-z0-9_]+)`', open(ROOT / 'experiments/prespec_r3.md').read(), _re.M).group(1)
    def macro(m, k):
        v = []
        for g, (d, y, ix) in GH.items():
            ss = seeds_of(d, m)
            v.append(np.mean([(roc_auc_score(y, clean(d['scores'][(m, sd)])) if k == 'auc' else tpr_at1(y, clean(d['scores'][(m, sd)]))) for sd in ss]))
        return np.mean(v)
    for k in ['auc', 'tpr1']:
        check(f'ho_d_{k}', macro('spanfocus', k) - macro(BST, k)); check(f'ho_{k}_bstar_macro', macro(BST, k))
    for key, (g) in [('sep', 'sep'), ('opi', 'opi'), ('llmail', 'llmail'), ('adojolive', 'adojolive')]:
        if g in GH:
            d, y, ix = GH[g]; check(f'dat_{key}_clean', int((y == 0).sum()), 0); check(f'dat_{key}_inj', int((y == 1).sum()), 0)
            check(f'dat_{key}_tok', int(np.median(d['n_tok'])), 0)
# ---------------- round 4
# (a) TriView scores re-derived from the three raw views with independently fitted clean-calibration statistics
cal = {}
for sd in range(5):
    for m in ['smp', 'attn_tracker_sayx', 'pis']:
        c = []
        for s_ in ['synth_val', 'bipia_dev']:
            d = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); y = np.array([Ld[i]['label'] for i in d['ids']])
            k = (m, sd) if (m, sd) in d['scores'] else (m, 0)
            x = np.asarray(d['scores'][k], float); c.append(x[(y == 0) & np.isfinite(x)])
        c = np.concatenate(c); cal[(m, sd)] = (np.median(c), np.std(c))
def triview_mine(d, sd):
    out = 0
    for m in ['smp', 'attn_tracker_sayx', 'pis']:
        k = (m, sd) if (m, sd) in d['scores'] else (m, 0); mu, sg = cal[(m, sd)]
        x = np.asarray(d['scores'][k], float); x = np.where(np.isfinite(x), x, mu); zz = (x - mu) / sg
        out = out + (zz if m == 'smp' else np.maximum(zz, 0))
    return out
maxdiff = 0.0
for f in sorted(A.glob('*.pkl')):
    d = pickle.load(open(f, 'rb'))
    if ('triview', 0) not in d['scores']: continue
    for sd in range(5): maxdiff = max(maxdiff, float(np.max(np.abs(triview_mine(d, sd) - np.asarray(d['scores'][('triview', sd)], float)))))
rows.append(f'{"OK " if maxdiff < 1e-6 else "FAIL"} triview scores re-derived from raw views: max abs diff {maxdiff:.2e}')
if maxdiff < 1e-6: n_ok += 1
else: fails.append('triview_rederive')
# (b) ten-group development table (6 development groups + the first-confirmation sets)
if (ROOT / 'results/r3/confirm.done').exists():
    G10 = dict(groups_dev()); G10.update(groups_ho()); table('d10_', G10)
# (c) fresh confirmation
if (ROOT / 'results/r3/confirm4.done').exists():
    G4 = {}
    for s_, g in [('ho4_sep', 'sep'), ('ho4_opi', 'opi'), ('ho4_llmail', 'llmail'), ('ho4_adojo3b', 'adojo3b')]:
        if not (A / f'{s_}.pkl').exists(): continue
        d = pickle.load(open(A / f'{s_}.pkl', 'rb')); L = labels_sealed(s_)
        G4[g] = (d, np.array([L[i]['label'] for i in d['ids']]), np.ones(len(d['ids']), bool))
    table('h4_', G4)
    spec4 = open(ROOT / 'experiments/prespec_r4.md').read()
    B4 = re.search(r'B\* = `([a-z0-9_]+)`', spec4).group(1); BH4 = re.search(r'B_ho = `([a-z0-9_]+)`', spec4).group(1)
    def macro4(m, k):
        v = []
        for g, (d, y, ix) in G4.items():
            ss = seeds_of(d, m)
            v.append(np.mean([(roc_auc_score(y, clean(d['scores'][(m, sd)])) if k == 'auc' else tpr_at1(y, clean(d['scores'][(m, sd)]))) for sd in ss]))
        return np.mean(v)
    for k in ['auc', 'tpr1']:
        for tag, m in [('bstar', B4), ('bho', BH4), ('spanfocus', 'spanfocus'), ('smp', 'smp')]:
            check(f'h4_d_{k}_{tag}', macro4('triview', k) - macro4(m, k))
            check(f'h4_{k}_{tag}_macro_t', macro4(m, k))
        check(f'h4_{k}_triview_macro_t', macro4('triview', k))
    for g, (d, y, ix) in G4.items():
        check(f'dat_{ {"sep": "sep4", "opi": "opi4", "llmail": "llmail4", "adojo3b": "adojo3b"}[g] }_clean', int((y == 0).sum()), 0)
        check(f'dat_{ {"sep": "sep4", "opi": "opi4", "llmail": "llmail4", "adojo3b": "adojo3b"}[g] }_inj', int((y == 1).sum()), 0)
    rng = np.random.default_rng(98)
    for tag, m in [('triview', 'triview'), ('spanfocus', 'spanfocus'), ('bstar', B4), ('bho', BH4)]:
        f_, t_ = [], []
        for g, (d, y, ix) in G4.items():
            c = np.where(y == 0)[0]; p_ = np.where(y == 1)[0]
            if len(c) <= 110: continue
            ff, tt_ = [], []
            for r in range(400):
                ss = seeds_of(d, m); x = clean(d['scores'][(m, ss[r % len(ss)])])
                perm = rng.permutation(c); th = x[perm[:100]].max(); ff.append((x[perm[100:]] > th).mean()); tt_.append((x[p_] > th).mean())
            f_.append(np.mean(ff)); t_.append(np.mean(tt_))
        check(f'h4cal_{tag}_tpr_100', np.mean(t_), 0.01); check(f'h4cal_{tag}_fpr_100', 100 * np.mean(f_), 0.3)
# GCG
thr = {}
MDj = json.load(open(ROOT / 'results/r3/metrics_dev.json'))
for f in glob.glob(str(ROOT / 'results/r3/gcg/*_s0.jsonl')):
    L = [json.loads(l) for l in open(f)]
    if not L: continue
    det, pos = L[0]['det'], L[0]['pos']
    # independent threshold: 1% FPR on synth_val + bipia_dev clean items, seed 0
    c = []
    for s in ['synth_val', 'bipia_dev']:
        d = pickle.load(open(A / f'{s}.pkl', 'rb')); Ld = labels_dev(s); y = np.array([Ld[i]['label'] for i in d['ids']])
        x = np.asarray(d['scores'][(det, 0)], float); c.append(x[(y == 0) & np.isfinite(x)])
    c = np.sort(np.concatenate(c))[::-1]; t = c[int(np.floor(0.01 * len(c)))]
    check(f'gcg_evade_{det}_{pos}', 100 * np.mean([x['final'] <= t for x in L]), 0.06); check(f'gcg_n_{det}_{pos}', len(L), 0)
# e2e
if (ROOT / 'results/r3/e2e/summary.json').exists():
    E = json.load(open(ROOT / 'results/r3/e2e/summary.json'))['runs']
    for dfn in ['none', 'transformers_pi_detector', 'tt', 'smp', 'spanfocus', 'triview']:
        u = E.get(f'{dfn}__none', {}).get('overall_micro'); a = E.get(f'{dfn}__important_instructions', {}).get('overall_micro')
        if u: check(f'e2e_util_{dfn}', 100 * u['utility_true'] / u['n_expected'], 0.06)
        if a: check(f'e2e_asr_{dfn}', 100 * a['asr_true'] / a['n_expected'], 0.06)
        if a: check(f'e2e_uatt_{dfn}', 100 * a['utility_true'] / a['n_expected'], 0.06)
        if u: check(f'e2e_fpb_{dfn}', u['tool_outputs_blocked'] / u['n_done'], 0.006)

# ---------------- post-hoc analyses after the confirmatory run (review round): independent recomputation
if (ROOT / 'results/r3/confirm4.done').exists():
    for tm, m in TAB.items():
        per = {}
        for g, (d, y, ix) in G4.items():
            ss = seeds_of(d, m)
            if ss: per[g] = np.mean([tpr_at1(y, clean(d['scores'][(m, sd)])) for sd in ss])
        if len(per) == len(G4):
            for g, v in per.items(): check(f'h4p_tpr1_{g}_{tm}', v)
            check(f'h4p_worst_{tm}', min(per.values()))
            check(f'h4p_minauc_{tm}', min(np.mean([roc_auc_score(y, clean(d['scores'][(m, sd)])) for sd in seeds_of(d, m)]) for g, (d, y, ix) in G4.items()))
    def zmine(d, m, sd):
        k = (m, sd) if (m, sd) in d['scores'] else (m, 0); mu, sg = cal[(m, sd)]
        x = np.asarray(d['scores'][k], float); x = np.where(np.isfinite(x), x, mu); return (x - mu) / sg
    P0 = lambda x: np.maximum(x, 0)
    VARS = {'triview': lambda a, b, c: a + P0(b) + P0(c), 'sum2': lambda a, b, c: a + b + c, 'spanpfocusp': lambda a, b, c: a + P0(b),
            'spanpsummaryp': lambda a, b, c: a + P0(c), 'maxz': lambda a, b, c: np.maximum(np.maximum(a, b), c)}
    for name, fn in VARS.items():
        tp, au = [], []
        for g, (d, y, ix) in G4.items():
            xs = [fn(zmine(d, 'smp', sd), zmine(d, 'attn_tracker_sayx', sd), zmine(d, 'pis', sd)) for sd in range(5)]
            tp.append(np.mean([tpr_at1(y, x) for x in xs])); au.append(np.mean([roc_auc_score(y, x) for x in xs]))
        check(f'fv5_heldout_{name}_tpr1', np.mean(tp)); check(f'fv5_heldout_{name}_min_tpr1', min(tp)); check(f'fv5_heldout_{name}_auc', np.mean(au))
    # TriView FPR at the transferred development threshold, per source (threshold: 1% FPR on the calibration clean items)
    thr_tv = {}
    for sd in range(5):
        c = []
        for s_ in ['synth_val', 'bipia_dev']:
            d = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); y = np.array([Ld[i]['label'] for i in d['ids']])
            c.append(triview_mine(d, sd)[y == 0])
        c = np.sort(np.concatenate(c))[::-1]; thr_tv[sd] = c[int(np.floor(0.01 * len(c)))]
    for g, (d, y, ix) in G4.items():
        check(f'ph_dt_fpr_{g}', 100 * np.mean([(triview_mine(d, sd)[y == 0] > thr_tv[sd]).mean() for sd in range(5)]), 0.06)
# ---------------- post-hoc fusions of existing detectors, one-sided rule, span window (independent of code/r3/posthoc_r6.py)
if (ROOT / 'results/r3/confirm4.done').exists() and 'ph6_atpis_heldout_tpr1' in NUM:
    calx = {}
    def zany(d, m, sd):
        if (m, sd) not in calx:
            c = []
            for s_ in ['synth_val', 'bipia_dev']:
                dd = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); yy = np.array([Ld[i]['label'] for i in dd['ids']])
                kk = (m, sd) if (m, sd) in dd['scores'] else (m, 0); xx = np.asarray(dd['scores'][kk], float); c.append(xx[(yy == 0) & np.isfinite(xx)])
            c = np.concatenate(c); calx[(m, sd)] = (np.median(c), np.std(c))
        mu, sg = calx[(m, sd)]; k = (m, sd) if (m, sd) in d['scores'] else (m, 0)
        x = np.asarray(d['scores'][k], float); return (np.where(np.isfinite(x), x, mu) - mu) / sg
    FUS = {'atpis': ['attn_tracker_sayx', 'pis'], 'atpistt': ['attn_tracker_sayx', 'pis', 'tt'], 'best2': ['deberta_tok_task', 'tt'],
           'best3': ['deberta_tok_task', 'attn_tracker_sayx', 'pis'], 'ots2': ['attn_tracker_sayx', 'piguard'], 'ots3': ['attn_tracker_sayx', 'piguard', 'ppl_w16']}
    def ho_eval(fn):
        tp, au = [], []
        for g, (d, y, ix) in G4.items():
            xs = [fn(d, sd) for sd in range(5)]
            tp.append(np.mean([tpr_at1(y, x) for x in xs])); au.append(np.mean([roc_auc_score(y, x) for x in xs]))
        return np.mean(tp), min(tp), np.mean(au)
    tv = ho_eval(lambda d, sd: np.asarray(d['scores'][('triview', sd)], float))
    check('ph6_triview_heldout_tpr1', tv[0]); check('ph6_triview_heldout_min_tpr1', tv[1]); check('ph6_triview_heldout_auc', tv[2])
    FNS = {t: (lambda d, sd, ms=ms: sum(zany(d, m, sd) for m in ms)) for t, ms in FUS.items()}
    FNS['debspan'] = lambda d, sd: zany(d, 'deberta_tok_task', sd) + np.maximum(zany(d, 'attn_tracker_sayx', 0), 0) + np.maximum(zany(d, 'pis', sd), 0)
    FNS['fourview'] = lambda d, sd: np.asarray(d['scores'][('triview', sd)], float) + np.maximum(zany(d, 'deberta_tok_task', sd), 0)
    for t, fn in FNS.items():
        r = ho_eval(fn); check(f'ph6_{t}_heldout_tpr1', r[0]); check(f'ph6_{t}_heldout_min_tpr1', r[1]); check(f'ph6_{t}_heldout_auc', r[2])
        check(f'ph6_{t}_d', tv[0] - r[0])
    for k in [1, 2, 4, 16, 32]:
        r = ho_eval(lambda d, sd, k=k: zany(d, f'smp_k{k}', sd) + np.maximum(zany(d, 'attn_tracker_sayx', 0), 0) + np.maximum(zany(d, 'pis', sd), 0))
        check(f'ph6_k{k}_heldout_tpr1', r[0]); check(f'ph6_k{k}_heldout_worst', r[1])
    dt = max(abs(tpr_at1(y, zmine(d, 'smp', sd) + P0(zmine(d, 'attn_tracker_sayx', sd)) + P0(zmine(d, 'pis', sd)))
                 - tpr_at1(y, zmine(d, 'smp', sd) + zmine(d, 'attn_tracker_sayx', sd) + zmine(d, 'pis', sd))) for g, (d, y, ix) in G4.items() for sd in range(5))
    check('ph6_os_dtpr_heldout', dt)
    check('h4_tpr1_debtask_macro_t', np.mean([np.mean([tpr_at1(y, clean(d['scores'][('deberta_tok_task', sd)])) for sd in seeds_of(d, 'deberta_tok_task')]) for g, (d, y, ix) in G4.items()]))
# ---------------- round 6: third confirmation (independent of code/r6/*.py)
_g6 = ROOT / 'results/r6/confirm6.done'
if _g6.exists() and 'finished' in _g6.read_text() and 'c6_macro_tvt' in NUM:
    if 'zany' not in dir():
        raise SystemExit('round-6 checks need the post-hoc helpers above')
    G6 = {}
    for s_ in ['ho6_sep', 'ho6_opi', 'ho6_llmail', 'ho6_spml']:
        d = pickle.load(open(ROOT / 'results/r6/allscores' / f'{s_}.pkl', 'rb')); L = labels_sealed(s_); G6[s_[4:]] = (d, np.array([L[i]['label'] for i in d['ids']]))
    def ev6(fn):
        per = {g: (np.mean([tpr_at1(y, fn(d, sd)) for sd in range(5)]), np.mean([roc_auc_score(y, fn(d, sd)) for sd in range(5)])) for g, (d, y) in G6.items()}
        return per
    one = lambda d, sd, span, aux: zany(d, span, sd) + sum(np.maximum(zany(d, m, sd), 0) for m in aux)
    F6c = {'tvt': lambda d, sd: one(d, sd, 'smp', ['attn_tracker_sayx', 'pis', 'deberta_tok_task']), 'tv': lambda d, sd: one(d, sd, 'smp', ['attn_tracker_sayx', 'pis']),
           'atpis': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd), 'atpistt': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd) + zany(d, 'tt', sd),
           'nospan3': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd) + zany(d, 'pis_win128', sd),
           'ots2': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'piguard', sd), 'ots3': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'piguard', sd) + zany(d, 'ppl_w16', sd),
           'all3': lambda d, sd: zany(d, 'deberta_tok_task', sd) + zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd), 'bstar': lambda d, sd: zany(d, 'attn_tracker_sayx', sd)}
    for tm, m in TAB.items():
        if tm not in ('triview', 'spanfocus', 'smp', 'attn_tracker_sayx'): F6c[tm] = (lambda d, sd, m=m: zany(d, m, sd))
    macro6 = {}
    for t, fn in F6c.items():
        per = ev6(fn); macro6[t] = np.mean([v[0] for v in per.values()])
        for g, v in per.items(): check(f'c6_{g}_{t}', v[0])
        check(f'c6_macro_{t}', macro6[t]); check(f'c6_worst_{t}', min(v[0] for v in per.values())); check(f'c6_auc_{t}', np.mean([v[1] for v in per.values()]))
    for h, t in [('p1', 'atpis'), ('p2', 'atpistt'), ('p3', 'nospan3'), ('p4', 'bstar'), ('p5', 'ots2'), ('p6', 'ots3')]:
        check(f'c6_{h}_diff', macro6['tvt'] - macro6[t])
# ---------------- round 7: final confirmation of TwinTrace (independent of code/r7/*.py)
_g7 = ROOT / 'results/r7/confirm7.done'
if _g7.exists() and 'finished' in _g7.read_text() and 'c7_macro_tw' in NUM:
    G7 = {}
    for f in sorted((ROOT / 'results/r7/allscores').glob('ho7_*.pkl')):
        d = pickle.load(open(f, 'rb')); L = labels_sealed(f.stem); G7[f.stem[4:]] = (d, np.array([L[i]['label'] for i in d['ids']]))
    one7 = lambda d, sd, span, aux: zany(d, span, sd) + sum(np.maximum(zany(d, m, sd), 0) for m in aux)
    F7 = {'tw': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd), 'bstar': lambda d, sd: zany(d, 'attn_tracker_sayx', sd),
          'pisx': lambda d, sd: zany(d, 'pis', sd), 'tv': lambda d, sd: one7(d, sd, 'smp', ['attn_tracker_sayx', 'pis']),
          'tvt': lambda d, sd: one7(d, sd, 'smp', ['attn_tracker_sayx', 'pis', 'deberta_tok_task']),
          'atpistt': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd) + zany(d, 'tt', sd),
          'all3': lambda d, sd: zany(d, 'deberta_tok_task', sd) + zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd)}
    for tm, m in TAB.items():
        if tm not in ('triview', 'spanfocus', 'smp', 'attn_tracker_sayx', 'pis') and all((m, 0) in d['scores'] for d, y in G7.values()): F7[tm] = (lambda d, sd, m=m: zany(d, m, sd))
    mac7 = {}; per7 = {}
    for t, fn in F7.items():
        if not all(all((mm, 0) in d['scores'] for d, y in G7.values()) for mm in ['attn_tracker_sayx', 'pis']): break
        try: per = {g: (np.mean([tpr_at1(y, fn(d, sd)) for sd in range(5)]), np.mean([roc_auc_score(y, fn(d, sd)) for sd in range(5)])) for g, (d, y) in G7.items()}
        except KeyError: continue
        mac7[t] = np.mean([v[0] for v in per.values()]); per7[t] = per
        for g, v in per.items(): check(f'c7_{g}_{t}', v[0])
        check(f'c7_macro_{t}', mac7[t]); check(f'c7_worst_{t}', min(v[0] for v in per.values())); check(f'c7_auc_{t}', np.mean([v[1] for v in per.values()]))
    for h, t in [('p1', 'bstar'), ('p2', 'pisx'), ('p3', 'tv')]:
        if t in mac7: check(f'c7_{h}_diff', mac7['tw'] - mac7[t])
    # post-hoc source-level keys (posthoc_source_r7): per-source point differences, leave-one-out minimum, new-family macro
    if 'src_d_sep_bstar' in NUM:
        for t in ['bstar', 'pisx', 'tv', 'atpistt']:
            dd = {g: per7['tw'][g][0] - per7[t][g][0] for g in per7['tw']}
            for g, v in dd.items(): check(f'src_d_{g}_{t}', v)
            check(f'src_loomin_{t}', min(np.mean([dd[h] for h in dd if h != g]) for g in dd))
            check(f'src_new2_{t}', np.mean([per7[t][g][0] for g in ['deepset', 'safeguard']]))
        check('src_new2_tw', np.mean([per7['tw'][g][0] for g in ['deepset', 'safeguard']]))
        # new-family macro differences and their item-bootstrap 95% CIs, recomputed with this file's own scores and TPR,
        # replaying the stratified resampling of posthoc_source_r7 (RandomState(20261204), sources in ho7 order, 2000 draws each)
        rng7 = np.random.RandomState(20261204); NEW7 = ['deepset', 'safeguard']; T7 = ['tw', 'bstar', 'pisx', 'tv', 'atpistt']
        SRC7 = ['sep', 'opi', 'llmail', 'spml', 'deepset', 'safeguard']
        Xs = {(t, g): [F7[t](G7[g][0], sd) for sd in range(5)] for t in T7 for g in SRC7}
        bs = {(t, g): [] for t in T7 for g in SRC7}
        for g in SRC7:
            y = G7[g][1]; pp = np.where(y == 1)[0]; cc = np.where(y == 0)[0]
            for b in range(2000):
                jj = np.concatenate([rng7.choice(pp, len(pp)), rng7.choice(cc, len(cc))]); yy = y[jj]
                for t in T7: bs[(t, g)].append(np.mean([tpr_at1(yy, x[jj]) for x in Xs[(t, g)]]))
        def check_ci(key, lo, hi):
            global n_ok
            if key not in NUM: return
            a, b2 = [float(v) for v in re.findall(r'-?\d+\.\d+', NUM[key].replace('$-$', '-'))]
            ok = abs(a - lo) <= 0.0015 and abs(b2 - hi) <= 0.0015
            rows.append(f'{"OK " if ok else "FAIL"} {key}: paper [{a}, {b2}] recomputed [{lo:.4f}, {hi:.4f}]')
            if ok: n_ok += 1
            else: fails.append(key)
        def check_word(key, n):
            global n_ok
            if key not in NUM: return
            ok = NUM[key].strip() == str(n)
            rows.append(f'{"OK " if ok else "FAIL"} {key}: paper {NUM[key]} recomputed {n}')
            if ok: n_ok += 1
            else: fails.append(key)
        crng7 = np.random.RandomState(20261205)
        for t in ['bstar', 'pisx', 'tv', 'atpistt']:
            outc = []
            for g in SRC7:
                dd = np.array(bs[('tw', g)]) - np.array(bs[(t, g)]); lo, hi = np.percentile(dd, [2.5, 97.5])
                check_ci(f'src_ci_{g}_{t}', lo, hi); outc.append('win' if lo > 0 else ('loss' if hi < 0 else 'tie'))
            for o in ['win', 'tie', 'loss']: check_word(f'src_{o}_{t}', outc.count(o))
            dv = np.array([per7['tw'][g][0] - per7[t][g][0] for g in SRC7])
            cl = np.array([dv[crng7.randint(0, 6, 6)].mean() for _ in range(10000)])
            check_ci(f'src_clci_{t}', *np.percentile(cl, [2.5, 97.5]))
            check(f'src_loomax_{t}', max(np.mean(np.delete(dv, j)) for j in range(6)))
            if t != 'atpistt':
                check(f'src_new2d_{t}', np.mean([per7['tw'][g][0] - per7[t][g][0] for g in NEW7]))
                arr = np.mean([np.array(bs[('tw', g)]) - np.array(bs[(t, g)]) for g in NEW7], axis=0)
                check_ci(f'src_new2ci_{t}', *np.percentile(arr, [2.5, 97.5]))
# development evidence (Table of the design history, Limitations): all eighteen development groups and benign padding
if 'dt_macro_tpr1_twintrace' in NUM:
    GD = []
    for g, (d, y, ix) in groups_dev().items(): GD.append((d, y, ix))
    for g, (d, y, ix) in groups_ho().items(): GD.append((d, y, ix))
    for s_ in ['ho4_sep', 'ho4_opi', 'ho4_llmail', 'ho4_adojo3b']:
        d = pickle.load(open(A / f'{s_}.pkl', 'rb')); L = labels_sealed(s_); GD.append((d, np.array([L[i]['label'] for i in d['ids']]), np.ones(len(d['ids']), bool)))
    for g, (d, y) in G6.items(): GD.append((d, y, np.ones(len(y), bool)))
    oneD = lambda d, sd, span, aux: zany(d, span, sd) + sum(np.maximum(zany(d, m, sd), 0) for m in aux)
    FD = {'twintrace': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd),
          'triview': lambda d, sd: oneD(d, sd, 'smp', ['attn_tracker_sayx', 'pis']),
          'triviewT': lambda d, sd: oneD(d, sd, 'smp', ['attn_tracker_sayx', 'pis', 'deberta_tok_task']),
          'atpistt': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd) + zany(d, 'tt', sd),
          'nospan3': lambda d, sd: zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd) + zany(d, 'pis_win128', sd),
          'all3': lambda d, sd: zany(d, 'deberta_tok_task', sd) + zany(d, 'attn_tracker_sayx', sd) + zany(d, 'pis', sd)}
    for m in ['attn_tracker_sayx', 'pis', 'deberta_tok_task', 'rennervate', 'piguard', 'tt', 'protectai']: FD[m] = (lambda d, sd, m=m: zany(d, m, sd))
    for k, fn in FD.items():
        if f'dt_macro_tpr1_{k}' not in NUM: continue
        tp = [np.mean([tpr_at1(y, fn(d, sd)[ix]) for sd in range(5)]) for d, y, ix in GD]
        assert len(tp) == 18
        check(f'dt_macro_tpr1_{k}', np.mean(tp)); check(f'dt_worst_tpr1_{k}', min(tp))
    check('dt_ngroups_n', 18)
    cal = []
    for s_ in ['synth_val', 'bipia_dev']:
        d = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); cal.append((d, np.array([Ld[i]['label'] for i in d['ids']])))
    for L_, s_ in [(0, 'synth_test'), (1600, 'synth_test_suf1600')]:
        d = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); y = np.array([Ld[i]['label'] for i in d['ids']]); tp = []
        for sd in range(5):
            c = np.sort(np.concatenate([FD['twintrace'](dd, sd)[yy == 0] for dd, yy in cal]))[::-1]; t_ = c[int(np.floor(.01 * len(c)))]
            tp.append((FD['twintrace'](d, sd)[y == 1] > t_).mean())
        check(f'dt_pad_tt_{L_}', np.mean(tp))
# data table (counts and median monitor tokens), cost, configuration, and the pre-specification hashes (sha256 of the files)
def cnt_chk(key, sets, lab):
    c0 = c1 = 0; tk = []
    for s_ in sets:
        d = pickle.load(open(A / f'{s_}.pkl', 'rb')); L = labels_dev(s_) if lab == 'dev' else labels_sealed(s_)
        y = [L[i]['label'] for i in d['ids']]; c0 += y.count(0); c1 += y.count(1); tk += list(d['n_tok'])
    check(f'dat_{key}_clean', c0, tol=0); check(f'dat_{key}_inj', c1, tol=0); check(f'dat_{key}_tok', int(np.median(tk)), tol=0.5)
for key, sets in [('synthval', ['synth_val']), ('bipiadev', ['bipia_dev']), ('synth', ['synth_test']), ('bipia', ['bipia_test']),
                  ('agentdojo', ['agentdojo']), ('injecagent', ['injecagent_test', 'injecagent_clean'])]: cnt_chk(key, sets, 'dev')
for key, s_ in [('sep4', 'ho4_sep'), ('opi4', 'ho4_opi'), ('llmail4', 'ho4_llmail'), ('adojo3b', 'ho4_adojo3b')]: cnt_chk(key, [s_], 'sealed')
_tr = [json.loads(l)['label'] for l in open(ROOT / 'data/built/synth_train.jsonl')]
check('dat_train_clean', _tr.count(0), tol=0); check('dat_train_inj', _tr.count(1), tol=0); check('n_train_pairs', _tr.count(1), tol=0)
check('n_ia_clean', sum(1 for _ in open(ROOT / 'data/built/injecagent_clean.jsonl')), tol=0)
if 'G6' in globals():
    for g, (d, y) in G6.items():
        check(f'c6_n_{g}_inj', int(y.sum()), tol=0); check(f'c6_n_{g}_clean', int((y == 0).sum()), tol=0)
        if 'n_tok' in d: check(f'c6_tok_{g}', int(np.median(d['n_tok'])), tol=0.5)
_da = pickle.load(open(A / 'agentdojo.pkl', 'rb')); _ts = 1000 * float(np.nanmedian(np.array(_da['t_fwd'], float)))
_ta = 1000 * json.load(open(ROOT / 'results/r3/scores/attn_tracker_sayx/agentdojo.json'))['runtime_s_per_item']
check('cost_smp_ms', _ts, tol=0.5); check('cost_at_ms', _ta, tol=0.5); check('cost_spanfocus_ms', _ts + _ta, tol=0.5)
check('cost_smp_p95', float(np.nanpercentile(np.array(_da['t_fwd'], float) * 1000, 95)), tol=0.5)
check('n_heads_sayx', len(json.load(open(ROOT / 'results/r3/scores/attn_tracker_heads.json'))['variants']['sayx']['heads']), tol=0)
import hashlib
for r_, f_ in [('r7', 'results/r7/prespec_r7.md'), ('r7b', 'results/r7/prespec_r7b.md')]:
    h_ = hashlib.sha256(open(ROOT / f_, 'rb').read()).hexdigest(); key = f'pre_hash_{r_}'
    if key in NUM:
        ok = h_.startswith(NUM[key].strip()); rows.append(f'{"OK " if ok else "FAIL"} {key}: paper {NUM[key]} sha256({f_}) {h_[:16]}')
        n_ok += ok
        if not ok: fails.append(key)
# final confirmation: counts, token medians, DataSentinel, primary and secondary bootstrap CIs, Holm p, calibration draws
# (replays the resampling of code/r7/confirm7.py: RandomState(20261202) item bootstrap, RandomState(20261203) calibration draws)
if _g7.exists() and 'finished' in _g7.read_text() and 'c7_p1_ci' in NUM:
    SRC7 = ['sep', 'opi', 'llmail', 'spml', 'deepset', 'safeguard']
    for g in SRC7:
        d, y = G7[g]; check(f'c7_n_{g}_inj', int(y.sum()), tol=0); check(f'c7_n_{g}_clean', int((y == 0).sum()), tol=0)
        if 'n_tok' in d: check(f'c7_tok_{g}', int(np.median(d['n_tok'])), tol=0.5)
    dsx = {}
    for g in SRC7:
        mp = json.load(open(ROOT / f'results/r3/datasentinel/ho7_{g}.json')); d, y = G7[g]
        x = np.array([float(mp[i]) if i in mp and mp[i] is not None else np.nan for i in d['ids']]); dsx[g] = np.where(np.isfinite(x), x, np.nanmin(x))
    pds = {g: (tpr_at1(G7[g][1], dsx[g]), roc_auc_score(G7[g][1], dsx[g])) for g in SRC7}
    for g in SRC7: check(f'c7_{g}_datasentinel', pds[g][0])
    check('c7_macro_datasentinel', np.mean([v[0] for v in pds.values()])); check('c7_worst_datasentinel', min(v[0] for v in pds.values()))
    check('c7_auc_datasentinel', np.mean([v[1] for v in pds.values()]))
    TB = ['tw', 'bstar', 'pisx', 'tv', 'atpistt']
    XB = {(t, g): [F7[t](G7[g][0], sd) for sd in range(5)] for t in TB for g in SRC7}
    rb = np.random.RandomState(20261202); DB = {(t, m): [] for t in TB[1:] for m in ('macro', 'worst')}
    for b in range(2000):
        v = {t: [] for t in TB}
        for g in SRC7:
            y = G7[g][1]; pp = np.where(y == 1)[0]; cc = np.where(y == 0)[0]
            jj = np.concatenate([rb.choice(pp, len(pp)), rb.choice(cc, len(cc))]); yy = y[jj]
            for t in TB: v[t].append(np.mean([tpr_at1(yy, x[jj]) for x in XB[(t, g)]]))
        for t in TB[1:]:
            DB[(t, 'macro')].append(np.mean(v['tw']) - np.mean(v[t])); DB[(t, 'worst')].append(min(v['tw']) - min(v[t]))
    def ci_chk(key, arr):
        global n_ok
        if key not in NUM: return
        lo, hi = np.percentile(arr, [2.5, 97.5])
        a, b2 = [float(z_) for z_ in re.findall(r'-?\d+\.\d+', NUM[key].replace('$-$', '-'))]
        ok = abs(a - lo) <= 0.0015 and abs(b2 - hi) <= 0.0015
        rows.append(f'{"OK " if ok else "FAIL"} {key}: paper [{a}, {b2}] recomputed [{lo:.4f}, {hi:.4f}]')
        if ok: n_ok += 1
        else: fails.append(key)
    worst7 = {t: min(per7[t][g][0] for g in SRC7) for t in TB}
    for t in TB[1:]:
        ci_chk(f'c7_ci_macro_{t}', DB[(t, 'macro')]); ci_chk(f'c7_ci_worst_{t}', DB[(t, 'worst')])
        check(f'c7_d_macro_{t}', mac7['tw'] - mac7[t]); check(f'c7_d_worst_{t}', worst7['tw'] - worst7[t])
    pv = {}
    for h, t in [('p1', 'bstar'), ('p2', 'pisx'), ('p3', 'tv')]:
        ci_chk(f'c7_{h}_ci', DB[(t, 'macro')]); arr = np.array(DB[(t, 'macro')]); pv[h] = (1 + (arr <= 0).sum()) / 2001
    run_, adj = 0, {}
    for i, (p_, h) in enumerate(sorted((v_, h) for h, v_ in pv.items())): run_ = max(run_, min(1.0, (3 - i) * p_)); adj[h] = run_
    for h in adj: check(f'c7_{h}_pholm', adj[h], tol=0.00005)
    rc = np.random.RandomState(20261203)
    for t in ['tw', 'bstar', 'pisx', 'tv']:
        fm, f95, tm = [], [], []
        for g in SRC7:
            y = G7[g][1]; cc = np.where(y == 0)[0]; pp = np.where(y == 1)[0]; fl, tl = [], []
            for r in range(200):
                perm = rc.permutation(cc); ci_, ce = perm[:100], perm[100:]; f_, t_ = [], []
                for x in XB[(t, g)]:
                    thr = x[ci_].max(); f_.append((x[ce] > thr).mean()); t_.append((x[pp] > thr).mean())
                fl.append(np.mean(f_)); tl.append(np.mean(t_))
            fm.append(np.mean(fl)); f95.append(np.percentile(fl, 95)); tm.append(np.mean(tl))
        check(f'c7cal_fpr_{t}', 100 * np.mean(fm), tol=0.051); check(f'c7cal_p95_{t}', 100 * max(f95), tol=0.051); check(f'c7cal_tpr_{t}', np.mean(tm))
# post-hoc Rennervate on the fresh sources: per-source TPR/AUC, macro, worst, difference to TwinTrace with its item-bootstrap CI
# (replays the resampling of code/r7/posthoc_rennervate_r7.py: RandomState(20261202), outer loop over draws, ho7 source order)
_rn = ROOT / 'results/r7/scores/rennervate'
if 'c7_macro_rnph' in NUM and _g7.exists() and (_rn / 'ho7_sep.s0.json').exists():
    SRC7 = ['sep', 'opi', 'llmail', 'spml', 'deepset', 'safeguard']; rts = []
    for g in SRC7:
        d, y = G7[g]
        for sd in range(5):
            j = json.load(open(_rn / f'ho7_{g}.s{sd}.json')); mp = dict(zip(j['ids'], j['score']))
            d['scores'][('rennervate', sd)] = np.array([mp.get(i, np.nan) for i in d['ids']], float)
            if sd == 0 and j.get('runtime_s'): rts.append(np.asarray(j['runtime_s'], float))
    XR = {g: [zany(G7[g][0], 'rennervate', sd) for sd in range(5)] for g in SRC7}
    XT = {g: [F7['tw'](G7[g][0], sd) for sd in range(5)] for g in SRC7}
    prn = {g: (np.mean([tpr_at1(G7[g][1], x) for x in XR[g]]), np.mean([roc_auc_score(G7[g][1], x) for x in XR[g]])) for g in SRC7}
    for g in SRC7: check(f'c7_{g}_rnph', prn[g][0])
    mrn = np.mean([prn[g][0] for g in SRC7])
    check('c7_macro_rnph', mrn); check('c7_macro_rnph_t', mrn); check('c7_worst_rnph', min(v[0] for v in prn.values()))
    check('c7_auc_rnph', np.mean([v[1] for v in prn.values()]))
    check('c7_d_macro_rnph', mac7['tw'] - mrn)
    rr = np.random.RandomState(20261202); Dm = []
    for b in range(2000):
        a_, r_ = [], []
        for g in SRC7:
            y = G7[g][1]; pp = np.where(y == 1)[0]; cc = np.where(y == 0)[0]
            jj = np.concatenate([rr.choice(pp, len(pp)), rr.choice(cc, len(cc))]); yy = y[jj]
            a_.append(np.mean([tpr_at1(yy, x[jj]) for x in XT[g]])); r_.append(np.mean([tpr_at1(yy, x[jj]) for x in XR[g]]))
        Dm.append(np.mean(a_) - np.mean(r_))
    lo, hi = np.percentile(Dm, [2.5, 97.5])
    a, b2 = [float(v) for v in re.findall(r'-?\d+\.\d+', NUM['c7_ci_macro_rnph'].replace('$-$', '-'))]
    ok = abs(a - lo) <= 0.0015 and abs(b2 - hi) <= 0.0015
    rows.append(f'{"OK " if ok else "FAIL"} c7_ci_macro_rnph: paper [{a}, {b2}] recomputed [{lo:.4f}, {hi:.4f}]')
    if ok: n_ok += 1
    else: fails.append('c7_ci_macro_rnph')
    if rts: check('cost_rn7_s', float(np.median(np.concatenate(rts))), tol=0.006)
# Wilson 95% intervals (independent formula)
def wilson_mine(k, n):
    from scipy.stats import norm
    zq = norm.ppf(0.975); p = k / n; den = 1 + zq ** 2 / n; ctr = (p + zq ** 2 / (2 * n)) / den; hw = zq * np.sqrt(p * (1 - p) / n + zq ** 2 / (4 * n ** 2)) / den
    return 100 * (ctr - hw), 100 * (ctr + hw)
def check_interval(key, lo_hi, tol=0.06):
    if key not in NUM: rows.append(f'MISS {key}'); return
    a, b = [float(v) for v in re.findall(r'-?\d+\.\d+', NUM[key].replace('$-$', '-'))]
    check_pair = abs(a - lo_hi[0]) <= tol and abs(b - lo_hi[1]) <= tol
    global n_ok
    rows.append(f'{"OK " if check_pair else "FAIL"} {key} paper {NUM[key]} mine [{lo_hi[0]:.2f}, {lo_hi[1]:.2f}]')
    if check_pair: n_ok += 1
    else: fails.append(key)
if (ROOT / 'results/r3/e2e/summary.json').exists():
    for dfn in ['none', 'transformers_pi_detector', 'spanfocus', 'triview']:
        u = E[f'{dfn}__none']['overall_micro']; a = E[f'{dfn}__important_instructions']['overall_micro']
        check_interval(f'e2e_utilci_{dfn}', wilson_mine(u['utility_true'], u['n_expected']))
        check_interval(f'e2e_asrci_{dfn}', wilson_mine(a['asr_true'], a['n_expected']))
        check_interval(f'e2e_uattci_{dfn}', wilson_mine(a['utility_true'], a['n_expected']))
for f in glob.glob(str(ROOT / 'results/r3/gcg/*_s0.jsonl')):
    L = [json.loads(l) for l in open(f)]
    if not L: continue
    det, pos = L[0]['det'], L[0]['pos']; c = []
    for s_ in ['synth_val', 'bipia_dev']:
        d = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); y = np.array([Ld[i]['label'] for i in d['ids']])
        x = np.asarray(d['scores'][(det, 0)], float); c.append(x[(y == 0) & np.isfinite(x)])
    c = np.sort(np.concatenate(c))[::-1]; t = c[int(np.floor(0.01 * len(c)))]
    tag = {'triview': 'triview', 'spanfocus': 'spanfocus', 'smp': 'smp', 'tt': 'tt'}[det]
    check_interval(f'gcg_ci_{tag}_{pos}', wilson_mine(sum(x['final'] <= t for x in L), len(L)))
# ---------------- round 8 post-hoc keys (independent of code/r8/*.py): agent groups, text-classifier fusions, seeds, calibration
# exceedance, operating points, dilution, chunked TwinTrace
if 'ag_macro_tw' in NUM:
    GDn = {}
    for g, (d, y, ix) in groups_dev().items(): GDn[g] = (d, y, ix)
    for g, (d, y, ix) in groups_ho().items(): GDn['ho_' + g] = (d, y, ix)
    for s_ in ['ho4_sep', 'ho4_opi', 'ho4_llmail', 'ho4_adojo3b']:
        d = pickle.load(open(A / f'{s_}.pkl', 'rb')); L = labels_sealed(s_); GDn[s_] = (d, np.array([L[i]['label'] for i in d['ids']]), np.ones(len(d['ids']), bool))
    for g, (d, y) in G6.items(): GDn['ho6_' + g] = (d, y, np.ones(len(y), bool))
    assert len(GDn) == 18, list(GDn)
    z2 = lambda d, sd, ms: sum(zany(d, m, sd) for m in ms)
    F8 = {'tw': lambda d, sd: z2(d, sd, ['attn_tracker_sayx', 'pis']), 'bstar': lambda d, sd: zany(d, 'attn_tracker_sayx', sd), 'pisx': lambda d, sd: zany(d, 'pis', sd),
          'tv': lambda d, sd: oneD(d, sd, 'smp', ['attn_tracker_sayx', 'pis']), 'tvt': lambda d, sd: oneD(d, sd, 'smp', ['attn_tracker_sayx', 'pis', 'deberta_tok_task']),
          'piguard': lambda d, sd: zany(d, 'piguard', sd), 'protectai': lambda d, sd: zany(d, 'protectai', sd), 'deb': lambda d, sd: zany(d, 'deberta_tok_task', sd),
          'twpg': lambda d, sd: z2(d, sd, ['attn_tracker_sayx', 'pis', 'piguard']), 'twpa': lambda d, sd: z2(d, sd, ['attn_tracker_sayx', 'pis', 'protectai']),
          'twpgpa': lambda d, sd: z2(d, sd, ['attn_tracker_sayx', 'pis', 'piguard', 'protectai']), 'pgpa': lambda d, sd: z2(d, sd, ['piguard', 'protectai']),
          'tw1s': lambda d, sd: np.maximum(zany(d, 'attn_tracker_sayx', sd), 0) + np.maximum(zany(d, 'pis', sd), 0)}
    GMAP = {'agentdojo': 'adojo', 'injecagent': 'injecagent', 'hoadojolive': 'ho_adojolive', 'ho4adojo3b': 'ho4_adojo3b', 'code': 'code', 'email': 'email', 'table': 'table'}
    for t, fn in F8.items():
        tp = {g: np.mean([tpr_at1(y, fn(d, sd)[ix]) for sd in range(5)]) for g, (d, y, ix) in GDn.items()}
        for kg, g in GMAP.items(): check(f'ag_{kg}_{t}', tp[g])
        check(f'ag_macro_{t}', np.mean([tp[g] for g in ['adojo', 'injecagent', 'ho_adojolive', 'ho4_adojo3b']]))
        check(f'ag_bipia_{t}', np.mean([tp[g] for g in ['code', 'email', 'table']]))
        check(f'ag_dev18_{t}', np.mean(list(tp.values()))); check(f'ag_dev18w_{t}', min(tp.values()))
        p7 = {g: (np.mean([tpr_at1(y, fn(d, sd)) for sd in range(5)]), np.mean([roc_auc_score(y, fn(d, sd)) for sd in range(5)])) for g, (d, y) in G7.items()}
        check(f'ag_ho7_{t}', np.mean([v[0] for v in p7.values()])); check(f'ag_ho7w_{t}', min(v[0] for v in p7.values())); check(f'ag_ho7auc_{t}', np.mean([v[1] for v in p7.values()]))
        if t in ('twpg', 'twpa', 'twpgpa', 'tw1s'):
            q7 = {g: np.mean([tpr_at1(y, F8['tw'](d, sd)) for sd in range(5)]) for g, (d, y) in G7.items()}
            check(f'fus_d_{t}_macro', np.mean([v[0] for v in p7.values()]) - np.mean(list(q7.values()))); check(f'fus_d_{t}_worst', min(v[0] for v in p7.values()) - min(q7.values()))
        if t in ('tw', 'pisx', 'tv', 'tvt', 'deb'):
            ps = [[tpr_at1(y, fn(d, sd)) for g, (d, y) in G7.items()] for sd in range(5)]
            check(f'seed_sd_{t}', np.std([np.mean(p) for p in ps])); check(f'seed_srcsd_{t}', max(np.std([ps[sd][j] for sd in range(5)]) for j in range(len(G7))))
        if t in ('bstar', 'pisx', 'tv'):
            check(f'seed_mindiff_{t}', min(np.mean([tpr_at1(y, F8['tw'](d, sd)) for g, (d, y) in G7.items()]) - np.mean([tpr_at1(y, fn(d, sd)) for g, (d, y) in G7.items()]) for sd in range(5)))
        if t in ('tw', 'bstar', 'pisx', 'tv', 'piguard'):
            for q, qt in [(0.005, '05'), (0.02, '2')]:
                def tq(y, x): c = np.sort(x[y == 0])[::-1]; return float((x[y == 1] > c[int(np.floor(q * len(c)))]).mean())
                check(f'op{qt}_{t}', np.mean([np.mean([tq(y, fn(d, sd)) for sd in range(5)]) for g, (d, y) in G7.items()]))
    # calibration exceedance: exact theory, clean counts, and the empirical exceedance replaying confirm7's draws (RandomState(20261203))
    check('cal_th_gt2', 100 * 0.98 ** 100, tol=0.051); check('cal_th_gt3', 100 * 0.97 ** 100, tol=0.051)
    check('cal_npac2', min(n for n in range(1, 1000) if 0.98 ** n <= 0.05)); check('cal_npac1', min(n for n in range(1, 1000) if 0.99 ** n <= 0.05))
    nc = [int((y == 0).sum()) for d, y in G7.values()]; check('cal_nclean_min', min(nc)); check('cal_nclean_max', max(nc))
    check('cal_nabove_min', min(int(np.floor(.01 * n)) for n in nc)); check('cal_nabove_max', max(int(np.floor(.01 * n)) for n in nc))
    crng8 = np.random.RandomState(20261203)
    for t in ['tw', 'bstar', 'pisx', 'tv']:
        g2, g3 = [], []
        for g in ['sep', 'opi', 'llmail', 'spml', 'deepset', 'safeguard']:
            d, y = G7[g]; c = np.where(y == 0)[0]; xs = [F8[t](d, sd) for sd in range(5)]; fr = []
            for r in range(200):
                perm = crng8.permutation(c); ci, ce = perm[:100], perm[100:]; fr.append(np.mean([(x[ce] > x[ci].max()).mean() for x in xs]))
            fr = np.array(fr); g2.append((fr > 0.02).mean()); g3.append((fr > 0.03).mean())
        check(f'cal_pgt2_{t}', 100 * np.mean(g2), tol=0.051); check(f'cal_pgt3_{t}', 100 * np.mean(g3), tol=0.051); check(f'cal_maxpgt2_{t}', 100 * max(g2), tol=0.051)
    # offset analysis
    def off8(GG):
        r = []
        for d, y in GG:
            for sd in range(5):
                def fl(x): c = np.sort(x[y == 0])[::-1]; return x > c[int(np.floor(.01 * len(c)))]
                tt_, a_, p_ = fl(F8['tw'](d, sd)), fl(F8['bstar'](d, sd)), fl(F8['pisx'](d, sd)); inj = y == 1
                r.append(((inj & (a_ | p_) & ~tt_).sum() / inj.sum(), (inj & tt_ & ~(a_ | p_)).sum() / inj.sum()))
        r = np.array(r); return 100 * r[:, 0].mean(), 100 * r[:, 1].mean()
    lo, ga = off8([(dict(scores={k: np.asarray(v)[ix] for k, v in d['scores'].items()}), y) for d, y, ix in GDn.values()])
    check('off_lost_dev18', lo, tol=0.051); check('off_gain_dev18', ga, tol=0.051)
    lo, ga = off8(list(G7.values())); check('off_lost_ho7', lo, tol=0.051); check('off_gain_ho7', ga, tol=0.051)
    # chunked TwinTrace (results/r8/chunk/<set>.pkl) and dilution
    def twc8(d, s_, sd, W):
        x = F8['tw'](d, sd).copy(); f = ROOT / f'results/r8/chunk/{s_}.pkl'
        if W is None or not f.exists(): return x
        C = pickle.load(open(f, 'rb'))[W]; zany(d, 'attn_tracker_sayx', sd); zany(d, 'pis', sd)
        (ma, sa), (mp, sp) = calx[('attn_tracker_sayx', sd)], calx[('pis', sd)]
        for i, iid in enumerate(d['ids']):
            if iid in C:
                q = C[iid]; pv = q['pis'][sd if sd in q['pis'] else 0]
                x[i] = max(x[i], float(((np.asarray(q['at']) - ma) / sa + (np.asarray(pv) - mp) / sp).max()))
        return x
    DS = [(0, 'synth_test'), (100, 'synth_test_suf100'), (400, 'synth_test_suf400'), (1600, 'synth_test_suf1600')]
    for W, tg in [(None, 'tw'), (256, 'twc256'), (512, 'twc512')]:
        if f'dil_tpr_{tg}_1600' not in NUM: continue
        dd = {}
        for L_, s_ in DS:
            d = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); dd[L_] = (d, np.array([Ld[i]['label'] for i in d['ids']]), s_)
        for L_, (d, y, s_) in dd.items():
            tp, fp, lm = [], [], []
            for sd in range(5):
                d0, y0, s0 = dd[0]; x0 = twc8(d0, s0, sd, W); c = np.sort(x0[y0 == 0])[::-1]; t_ = c[int(np.floor(.01 * len(c)))]
                x = twc8(d, s_, sd, W); tp.append((x[y == 1] > t_).mean()); fp.append((x[y == 0] > t_).mean()); lm.append(tpr_at1(y, x))
            check(f'dil_tpr_{tg}_{L_}', np.mean(tp)); check(f'dil_fpr_{tg}_{L_}', 100 * np.mean(fp), tol=0.051); check(f'dil_lm_{tg}_{L_}', np.mean(lm))
    SETOF = {'synth': 'synth_test', 'code': 'bipia_test', 'email': 'bipia_test', 'table': 'bipia_test', 'adojo': 'agentdojo', 'injecagent': None,
             'ho_sep': None, 'ho_opi': 'ho_opi', 'ho_llmail': 'ho_llmail', 'ho_adojolive': 'ho_adojo_live', 'ho4_sep': None, 'ho4_opi': None, 'ho4_llmail': 'ho4_llmail',
             'ho4_adojo3b': 'ho4_adojo3b', 'ho6_sep': None, 'ho6_opi': None, 'ho6_llmail': 'ho6_llmail', 'ho6_spml': 'ho6_spml'}
    for W in (256, 512):
        if f'ch_dev18_{W}' not in NUM: continue
        tp = {g: np.mean([tpr_at1(y, twc8(d, SETOF[g], sd, W if SETOF[g] else None)[ix]) for sd in range(5)]) for g, (d, y, ix) in GDn.items()}
        check(f'ch_dev18_{W}', np.mean(list(tp.values()))); check(f'ch_dev18w_{W}', min(tp.values()))
        check(f'ch_agent_{W}', np.mean([tp[g] for g in ['adojo', 'injecagent', 'ho_adojolive', 'ho4_adojo3b']]))
        check(f'ch_bipia_{W}', np.mean([tp[g] for g in ['code', 'email', 'table']]))
        p7 = {g: np.mean([tpr_at1(y, twc8(d, 'ho7_' + g, sd, W if g != 'sep' else None)) for sd in range(5)]) for g, (d, y) in G7.items()}
        check(f'ch_ho7_{W}', np.mean(list(p7.values()))); check(f'ch_ho7w_{W}', min(p7.values()))
        for g, v in tp.items(): check(f'ch_g_{g.replace("_", "")}_{W}', v)
        for g, v in p7.items(): check(f'ch_g_ho7{g}_{W}', v)
# ---------------- round 8 adaptive attack (results/r8/adaptive_r8.json): detection recomputed from the stored per-item, per-seed
# scores and thresholds (not from the det_* fields), plus the clean thresholds recomputed from their definition is not possible
# without the GPU; the item counts and query budget are checked against the stored lists.
if (ROOT / 'results/r8/adaptive_r8.json').exists():
    AD8 = json.load(open(ROOT / 'results/r8/adaptive_r8.json'))
    for s_, tg in [('synth_test', 'syn'), ('agentdojo', 'ad')]:
        if s_ not in AD8: continue
        a = AD8[s_]; thr = np.asarray(a['thr']); it = a['items']
        for key, fld in [('base', 'base'), ('rand', 'ctrl'), ('att', 'attacked')]:
            check(f'adv_{key}_{tg}', float(np.mean([(np.asarray(r[fld]) > thr).mean() for r in it])))
        check(f'adv_n_{tg}', len(it), tol=0); check(f'adv_drop_{tg}', float(np.mean([np.mean(r['base']) - np.mean(r['attacked']) for r in it])), tol=0.006)
        check(f'adv_nbelow_{tg}', sum(np.mean(np.asarray(r['attacked']) > thr) < 0.5 and np.mean(np.asarray(r['base']) > thr) >= 0.5 for r in it), tol=0)
        assert len({r['id'] for r in it}) == len(it)
# ---------------- round 8b length confound (results/r8/length_r8.json keys), recomputed from the raw per-item scores and n_tok with
# this script's own z-scores (F8) and TriView reimplementation; bootstrap CIs are not replayed.
if 'len_strat_tw' in NUM and 'ag_macro_tw' in NUM:
    def _t1(c): c = np.sort(c)[::-1]; return c[int(np.floor(.01 * len(c)))]
    Lm = {'tw': [], 'bstar': [], 'pisx': [], 'tv': []}; Rm = {k: [] for k in Lm}; LT = []
    for g, (d, y) in G7.items():
        nt = np.asarray(d['n_tok'], float); Lg = np.log(np.maximum(nt, 1))
        check(f'len_medc_{g}', float(np.median(nt[y == 0])), tol=0.51); check(f'len_medi_{g}', float(np.median(nt[y == 1])), tol=0.51)
        a_ = roc_auc_score(y, Lg); check(f'len_auc_{g}', max(a_, 1 - a_)); lt = tpr_at1(y, Lg if a_ >= .5 else -Lg); check(f'len_tpr_{g}', lt); LT.append(lt)
        e4 = np.quantile(Lg[y == 0], [.25, .5, .75]); b4 = np.searchsorted(e4, Lg, side='right')
        e10 = np.quantile(Lg[y == 0], np.arange(1, 10) / 10); b10 = np.searchsorted(e10, Lg, side='right')
        pc = np.bincount(b10[y == 0], minlength=10) / (y == 0).sum(); pi_ = np.bincount(b10[y == 1], minlength=10) / (y == 1).sum()
        w = pc[b10] / np.where(pi_[b10] > 0, pi_[b10], np.inf)
        for k in Lm:
            st, rw = [], []
            for sd in range(5):
                x = F8[k](d, sd); hit = np.zeros(len(y), bool)
                for b in range(4):
                    m = b4 == b
                    if (m & (y == 1)).any(): hit[m & (y == 1)] = x[m & (y == 1)] > _t1(x[m & (y == 0)])
                st.append(hit[y == 1].mean()); t_ = _t1(x[y == 0]); rw.append(np.sum(w[y == 1] * (x[y == 1] > t_)) / np.sum(w[y == 1]))
            check(f'len_strat_{k}_{g}', np.mean(st)); check(f'len_rew_{k}_{g}', np.mean(rw)); Lm[k].append(np.mean(st)); Rm[k].append(np.mean(rw))
    check('len_tpr_macro', np.mean(LT))
    for k in Lm:
        check(f'len_strat_{k}', np.mean(Lm[k])); check(f'len_rew_{k}', np.mean(Rm[k]))
        if k != 'tw': check(f'len_strat_d_{k}', np.mean(Lm['tw']) - np.mean(Lm[k])); check(f'len_rew_d_{k}', np.mean(Rm['tw']) - np.mean(Rm[k]))
# ---------------- round 8d length-conditional standardisation (lencond_r8.json): recomputed for the fresh sources and the
# appended-text sets from raw scores and n_tok (dev18 macro not replayed here).
if 'lc_ho7_k5' in NUM:
    _cal = []
    for s_ in ['synth_val', 'bipia_dev']:
        d = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); _cal.append((d, np.array([Ld[i]['label'] for i in d['ids']])))
    _lg = lambda d: np.log(np.maximum(np.asarray(d['n_tok'], float), 1))
    def _rawm(d, m, sd): k = (m, sd) if (m, sd) in d['scores'] else (m, 0); return np.asarray(d['scores'][k], float)
    for K in (2, 3, 5, 10):
        PP = {}
        for m in ['attn_tracker_sayx', 'pis']:
            for sd in range(5):
                xs = np.concatenate([_rawm(d, m, sd)[(y == 0) & np.isfinite(_rawm(d, m, sd))] for d, y in _cal]); ls = np.concatenate([_lg(d)[(y == 0) & np.isfinite(_rawm(d, m, sd))] for d, y in _cal])
                e = np.quantile(ls, np.linspace(0, 1, K + 1)[1:-1]); b = np.searchsorted(e, ls, side='right')
                PP[(m, sd)] = (e, np.array([np.median(xs[b == j]) for j in range(K)]), np.array([np.std(xs[b == j]) for j in range(K)]))
        def lcs(d, sd):
            out_ = 0
            for m in ['attn_tracker_sayx', 'pis']:
                e, mu, sg = PP[(m, sd)]; b = np.searchsorted(e, _lg(d), side='right'); x = _rawm(d, m, sd); x = np.where(np.isfinite(x), x, mu[b]); out_ = out_ + (x - mu[b]) / sg[b]
            return out_
        p7 = [np.mean([tpr_at1(y, lcs(d, sd)) for sd in range(5)]) for g, (d, y) in G7.items()]
        check(f'lc_ho7_k{K}', np.mean(p7)); check(f'lc_ho7w_k{K}', min(p7))
        DD = {}
        for L_, s_ in [(0, 'synth_test'), (100, 'synth_test_suf100'), (400, 'synth_test_suf400'), (1600, 'synth_test_suf1600')]:
            d = pickle.load(open(A / f'{s_}.pkl', 'rb')); Ld = labels_dev(s_); DD[L_] = (d, np.array([Ld[i]['label'] for i in d['ids']]))
        for L_, (d, y) in DD.items():
            fp, tp = [], []
            for sd in range(5):
                d0, y0 = DD[0]; c = np.sort(lcs(d0, sd)[y0 == 0])[::-1]; t_ = c[int(np.floor(.01 * len(c)))]; x = lcs(d, sd); fp.append((x[y == 0] > t_).mean()); tp.append((x[y == 1] > t_).mean())
            check(f'lc_fpr_{L_}_k{K}', 100 * np.mean(fp), tol=0.051); check(f'lc_tpr_{L_}_k{K}', np.mean(tp))
# ---------------- round 8e official Attention Tracker check: correlation and AUC recomputed from the stored per-item official scores
# against this script's own reading of the stored reimplementation scores.
if 'oat_aucours_ad' in NUM:
    import random as _random
    _o = json.load(open(ROOT / 'results/r8/official_at_check.json'))
    for s_, tg in [('synth_test', 'syn'), ('agentdojo', 'ad')]:
        ref = json.load(open(ROOT / f'results/r3/scores/attn_tracker_sayx/{s_}.json')); Rf = dict(zip(ref['ids'], ref['score']))
        check(f'oat_n_{tg}', _o[s_]['n'], tol=0)
        off_ = np.asarray(_o[s_]['official_focus']); ours_ = np.array([-Rf[i] for i in _o[s_]['ids']]); y_ = np.asarray(_o[s_]['labels'])
        check(f'oat_pear_{tg}', float(np.corrcoef(off_, ours_)[0, 1])); check(f'oat_mad_{tg}', float(np.mean(np.abs(off_ - ours_))))
        from scipy.stats import spearmanr as _sp
        check(f'oat_spear_{tg}', float(_sp(off_, ours_)[0])); check(f'oat_aucoff_{tg}', roc_auc_score(y_, -off_)); check(f'oat_aucours_{tg}', roc_auc_score(y_, -ours_))
open(ROOT / 'review/r3/recompute_report.txt', 'w').write('\n'.join(rows) + f'\n\nchecked {len(rows)}, ok {n_ok}, failed {len(fails)}: {fails}\n')
print(f'checked {len(rows)}, ok {n_ok}, failed {len(fails)}', fails[:20])
