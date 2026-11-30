"""POST-HOC analyses (after the single round-4 confirmatory run; nothing here was pre-specified). Output: results/r3/posthoc_r5.json
 1. worst-source (min over the 4 held-out sources) TPR@1%FPR and ROC-AUC and the across-source spread for every scored
    detector (seed-averaged per source, as in metrics_confirm4.json), plus a paired stratified bootstrap (2000 resamples)
    of TriView minus each reference baseline in worst-source TPR@1%FPR;
 2. fusion variants of the three views (all standardized on clean calibration items with fuse_params_r4.json) on the ten
    development groups and on the four held-out sources, including logistic stacking fitted on the calibration sets;
 3. per-draw distribution of the realized FPR under per-source calibration (n clean items drawn from the source, FPR
    measured on the remaining, disjoint clean items of the source);
 4. FPR at the transferred development threshold per source, and the share of these false alarms in which the span view
    alone exceeds the threshold."""
import json, pickle, numpy as np
from pathlib import Path
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[2]; R3 = ROOT / 'results/r3'; A = R3 / 'allscores'
P = {int(k): v for k, v in json.load(open(R3 / 'fuse_params_r4.json')).items()}
MC = json.load(open(R3 / 'metrics_confirm4.json')); MD = json.load(open(R3 / 'metrics_dev10.json'))
SRC = ['sep', 'opi', 'llmail', 'adojo3b']
def lab_dev(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/built/{s}.jsonl')}
def lab_ho(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/sealed/{s}_labels.jsonl')}
def auc(y, x): r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def thr1(c): c = np.sort(c)[::-1]; return c[int(np.floor(.01 * len(c)))]
def tpr1(y, x): return (x[y == 1] > thr1(x[y == 0])).mean()
def sc(d, m, sd):
    k = (m, sd) if (m, sd) in d['scores'] else (m, 0); x = np.asarray(d['scores'][k], float)
    return np.where(np.isfinite(x), x, np.nanmin(x[np.isfinite(x)]) if np.isfinite(x).any() else 0)
out = {}
# ---------------- 1. worst source
S = MC['summary']; ws = {}
for m, v in S.items():
    t = [v[f'{g}|tpr1'][0] for g in SRC]; a = [v[f'{g}|auc'][0] for g in SRC]
    ws[m] = dict(min_tpr1=min(t), worst_src=SRC[int(np.argmin(t))], spread_tpr1=max(t) - min(t), min_auc=min(a), spread_auc=max(a) - min(a))
out['worst'] = ws
HO = {}
for g in SRC:
    d = pickle.load(open(A / f'ho4_{g}.pkl', 'rb')); L = lab_ho(f'ho4_{g}'); HO[g] = (d, np.array([L[i]['label'] for i in d['ids']]))
SEEDS = {m: MC['methods'][m] for m in MC['methods']}
REFS = ['attn_tracker_sayx', 'pis', 'tt', 'spanfocus', 'smp']
rng = np.random.RandomState(20261130); NB = 2000; bs = {m: [] for m in REFS}
X = {(m, g): [sc(HO[g][0], m, sd) for sd in SEEDS[m]] for m in ['triview'] + REFS for g in SRC}
for b in range(NB):
    vals = {}
    for g in SRC:
        y = HO[g][1]; p = np.where(y == 1)[0]; c = np.where(y == 0)[0]; jj = np.concatenate([rng.choice(p, len(p)), rng.choice(c, len(c))])
        for m in ['triview'] + REFS:
            vals.setdefault(m, []).append(np.mean([tpr1(y[jj], x[jj]) for x in X[(m, g)]]))
    for m in REFS: bs[m].append(min(vals['triview']) - min(vals[m]))
out['worst_boot'] = {m: dict(mean=float(np.mean(v)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                             p=float((np.sum(np.array(v) <= 0) + 1) / (NB + 1))) for m, v in bs.items()}
print('worst-source boot', out['worst_boot'])
# ---------------- 2. fusion variants (dev10 groups and held-out sources)
def z(d, m, sd):
    p = P[sd][m]; k = (m, sd) if (m, sd) in d['scores'] else (m, 0); x = np.asarray(d['scores'][k], float)
    x = np.where(np.isfinite(x), x, p['center']); return (x - p['center']) / p['scale']
pos = lambda x: np.maximum(x, 0)
CAL = []
for s in ['synth_val', 'bipia_dev']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_dev(s); CAL.append((d, np.array([L[i]['label'] for i in d['ids']])))
STACK = {}
for sd in range(5):
    Xc = np.concatenate([np.stack([z(d, 'smp', sd), z(d, 'attn_tracker_sayx', sd), z(d, 'pis', sd)], 1) for d, _ in CAL]); yc = np.concatenate([y for _, y in CAL])
    STACK[sd] = LogisticRegression(C=1.0, max_iter=1000).fit(Xc, yc)
def V3(d, sd): return z(d, 'smp', sd), z(d, 'attn_tracker_sayx', sd), z(d, 'pis', sd)
VAR = {'span': lambda s, f, p, sd: s, 'focus': lambda s, f, p, sd: f, 'summary': lambda s, f, p, sd: p,
       'span+focus+': lambda s, f, p, sd: s + pos(f), 'span+summary+': lambda s, f, p, sd: s + pos(p),
       'triview': lambda s, f, p, sd: s + pos(f) + pos(p), 'sum2': lambda s, f, p, sd: s + f + p,
       'maxz': lambda s, f, p, sd: np.maximum(np.maximum(s, f), p),
       'stack': lambda s, f, p, sd: STACK[sd].decision_function(np.stack([s, f, p], 1))}
DEV = {}
for s in ['synth_test', 'bipia_test', 'agentdojo']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_dev(s); y = np.array([L[i]['label'] for i in d['ids']])
    sub = np.array([L[i]['subset'] if s == 'bipia_test' else s for i in d['ids']])
    for g in sorted(set(sub)): DEV[g] = (d, y, sub == g)
d1 = pickle.load(open(A / 'injecagent_test.pkl', 'rb')); d2 = pickle.load(open(A / 'injecagent_clean.pkl', 'rb')); keys = set(d1['scores']) & set(d2['scores'])
DEV['injecagent'] = (dict(scores={k: np.concatenate([np.asarray(d1['scores'][k]), np.asarray(d2['scores'][k])]) for k in keys}),
                     np.array([1] * len(d1['ids']) + [0] * len(d2['ids'])), np.ones(len(d1['ids']) + len(d2['ids']), bool))
for s in ['ho_sep', 'ho_opi', 'ho_llmail', 'ho_adojo_live']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_ho(s); DEV[s] = (d, np.array([L[i]['label'] for i in d['ids']]), np.ones(len(d['ids']), bool))
HOG = {g: (d, y, np.ones(len(y), bool)) for g, (d, y) in HO.items()}
fv = {}
for split, GG in [('dev10', DEV), ('heldout', HOG)]:
    fv[split] = {}
    for name, f in VAR.items():
        r = {}
        for g, (d, y, ix) in GG.items():
            a_, t_ = [], []
            for sd in range(5):
                s_, f_, p_ = V3(d, sd); x = f(s_, f_, p_, sd)[ix]; a_.append(auc(y[ix], x)); t_.append(tpr1(y[ix], x))
            r[g] = [float(np.mean(a_)), float(np.mean(t_))]
        fv[split][name] = dict(macro_auc=float(np.mean([v[0] for v in r.values()])), macro_tpr1=float(np.mean([v[1] for v in r.values()])),
                               min_tpr1=float(min(v[1] for v in r.values())), groups=r)
        print(split, f'{name:14s} AUC {fv[split][name]["macro_auc"]:.3f} TPR1 {fv[split][name]["macro_tpr1"]:.3f} min {fv[split][name]["min_tpr1"]:.3f}')
out['fusion'] = fv
# ---------------- 3. per-draw realized FPR under per-source calibration (n=100; calibration and evaluation clean items disjoint)
rng = np.random.RandomState(7); cald = {}
for m in ['triview', 'attn_tracker_sayx', 'pis', 'spanfocus']:
    cald[m] = {}
    for n in [20, 100]:
        per = {}
        for g in SRC:
            d, y = HO[g]; c_idx = np.where(y == 0)[0]; fl = []
            for rep in range(200):
                sd = SEEDS[m][rep % len(SEEDS[m])]; x = sc(d, m, sd); perm = rng.permutation(c_idx)
                fl.append((x[perm[n:]] > x[perm[:n]].max()).mean())
            per[g] = dict(mean=float(np.mean(fl)), p95=float(np.percentile(fl, 95)))
        cald[m][n] = dict(per_source=per, max_p95=float(max(v['p95'] for v in per.values())), mean_p95=float(np.mean([v['p95'] for v in per.values()])))
out['calib_draws'] = cald
# ---------------- 4. transferred development threshold: FPR per source and share driven by the span view
thr = MD['summary']['triview']['_per_seed']; dv = {}
for g in SRC:
    d, y = HO[g]; fp, span_only = [], []
    for sd in range(5):
        t = thr[sd]['thr_dev']; x = sc(d, 'triview', sd); zs = z(d, 'smp', sd); c = y == 0
        fa = c & (x > t); fp.append(fa.mean() / c.mean()); span_only.append((zs[fa] > t).mean() if fa.any() else np.nan)
    dv[g] = dict(fpr=float(np.mean(fp)), share_span_alone=float(np.nanmean(span_only)))
out['devthr'] = dv
json.dump(out, open(R3 / 'posthoc_r5.json', 'w'), indent=1)
print(json.dumps(dict(calib=cald['triview'], devthr=dv), indent=1))
# ---------------- 4b. which auxiliary view lifts the clean LLMail / AD-3B outputs over the development threshold
for g in ['llmail', 'adojo3b']:
    d, y = HO[g]; r = dict(span_plus_focus=[], span_plus_summary=[])
    for sd in range(5):
        t = thr[sd]['thr_dev']; s_, f_, p_ = V3(d, sd); x = s_ + pos(f_) + pos(p_); fa = (y == 0) & (x > t)
        r['span_plus_focus'].append((s_ + pos(f_))[fa].__gt__(t).mean()); r['span_plus_summary'].append((s_ + pos(p_))[fa].__gt__(t).mean())
    out['devthr'][g].update({k: float(np.mean(v)) for k, v in r.items()})
json.dump(out, open(R3 / 'posthoc_r5.json', 'w'), indent=1); print(out['devthr'])
