"""POST-HOC analyses (review round 3; after the single round-4 confirmatory run). Output: results/r3/posthoc_r6.json
 1. fusions of EXISTING detectors without the span view, with the same clean-calibration standardization (median/SD of
    clean synth_val + bipia_dev scores per detector and seed) and an unweighted z-sum: fixed pairs/triples (Attention Tracker +
    PIShield-style probe, + TaskTracker probe) and the best 2- and 3-detector fusions of the seventeen baselines selected by
    macro TPR@1%FPR on the ten development groups; evaluated on the held-out sources with a paired stratified bootstrap
    (2000) of TriView minus fusion in macro and worst-source TPR@1%FPR;
 2. one-sided versus two-sided TriView: share of items with a negative auxiliary z, share of score pairs whose order differs,
    and per-group AUC / TPR differences at full precision;
 3. sensitivity of TriView to the span window k (span probes with k = 1, 2, 4, 16, 32 exist for every seed)."""
import json, pickle, itertools, numpy as np
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]; R3 = ROOT / 'results/r3'; A = R3 / 'allscores'
BASE = ['deberta_tok_task', 'deberta_tok', 'rennervate', 'attn_tracker_sayx', 'attn_tracker', 'tt', 'tt_win128', 'pis', 'pis_win128',
        'meanpool_doc_L4', 'meanpool_tok', 'piguard', 'protectai', 'bge', 'ppl_w16', 'ppl_mean', 'kad']
OTS = ['attn_tracker_sayx', 'attn_tracker', 'piguard', 'protectai', 'ppl_w16', 'ppl_mean', 'kad']  # not trained by us
SRC = ['sep', 'opi', 'llmail', 'adojo3b']
def lab_dev(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/built/{s}.jsonl')}
def lab_ho(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/sealed/{s}_labels.jsonl')}
def auc(y, x): r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def tpr1(y, x): c = np.sort(x[y == 0])[::-1]; return (x[y == 1] > c[int(np.floor(.01 * len(c)))]).mean()
def raw(d, m, sd):
    k = (m, sd) if (m, sd) in d['scores'] else (m, 0); return np.asarray(d['scores'][k], float)
CALD = []
for s in ['synth_val', 'bipia_dev']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_dev(s); CALD.append((d, np.array([L[i]['label'] for i in d['ids']])))
CAL = {}
def stats(m, sd):
    if (m, sd) not in CAL:
        c = np.concatenate([raw(d, m, sd)[(y == 0) & np.isfinite(raw(d, m, sd))] for d, y in CALD]); CAL[(m, sd)] = (float(np.median(c)), float(np.std(c)) or 1.0)
    return CAL[(m, sd)]
def z(d, m, sd):
    mu, sg = stats(m, sd); x = raw(d, m, sd); return (np.where(np.isfinite(x), x, mu) - mu) / sg
# groups
DEV = {}
for s in ['synth_test', 'bipia_test', 'agentdojo']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_dev(s); y = np.array([L[i]['label'] for i in d['ids']])
    sub = np.array([L[i]['subset'] if s == 'bipia_test' else s for i in d['ids']])
    for g in sorted(set(sub)): ix = sub == g; DEV[g] = (dict(scores={k: np.asarray(v)[ix] for k, v in d['scores'].items()}), y[ix])
d1 = pickle.load(open(A / 'injecagent_test.pkl', 'rb')); d2 = pickle.load(open(A / 'injecagent_clean.pkl', 'rb')); keys = set(d1['scores']) & set(d2['scores'])
DEV['injecagent'] = (dict(scores={k: np.concatenate([np.asarray(d1['scores'][k]), np.asarray(d2['scores'][k])]) for k in keys}),
                     np.array([1] * len(d1['ids']) + [0] * len(d2['ids'])))
for s in ['ho_sep', 'ho_opi', 'ho_llmail', 'ho_adojo_live']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_ho(s); DEV[s] = (d, np.array([L[i]['label'] for i in d['ids']]))
HO = {}
for g in SRC:
    d = pickle.load(open(A / f'ho4_{g}.pkl', 'rb')); L = lab_ho(f'ho4_{g}'); HO[g] = (d, np.array([L[i]['label'] for i in d['ids']]))
NSEED = {m: (5 if (m, 1) in HO['sep'][0]['scores'] else 1) for m in BASE + ['smp', 'triview']}
def fused(d, combo, sd): return sum(z(d, m, sd if NSEED[m] > 1 else 0) for m in combo)
def ev(GG, fn):
    r = {}
    for g, (d, y) in GG.items():
        xs = [fn(d, sd) for sd in range(5)]
        r[g] = (float(np.mean([auc(y, x) for x in xs])), float(np.mean([tpr1(y, x) for x in xs])))
    return dict(macro_auc=float(np.mean([v[0] for v in r.values()])), macro_tpr1=float(np.mean([v[1] for v in r.values()])),
                min_tpr1=float(min(v[1] for v in r.values())), groups=r)
out = {}
# ---- 1. fusions of existing detectors
tv = lambda d, sd: raw(d, 'triview', sd)
res = {'triview': dict(dev10=ev(DEV, tv), heldout=ev(HO, tv))}
dev_rank = {}
for r_ in (2, 3):
    for combo in itertools.combinations(BASE, r_):
        dev_rank[combo] = ev(DEV, lambda d, sd: fused(d, combo, sd))['macro_tpr1']
best2 = max((c for c in dev_rank if len(c) == 2), key=dev_rank.get); best3 = max((c for c in dev_rank if len(c) == 3), key=dev_rank.get)
ots2 = max((c for c in dev_rank if len(c) == 2 and set(c) <= set(OTS)), key=dev_rank.get)
ots3 = max((c for c in dev_rank if len(c) == 3 and set(c) <= set(OTS)), key=dev_rank.get)
FIX = {'ots2_dev': ots2, 'ots3_dev': ots3, 'at+pis': ('attn_tracker_sayx', 'pis'), 'at+pis+tt': ('attn_tracker_sayx', 'pis', 'tt'), 'pis+rennervate': ('pis', 'rennervate'),
       'pis+deberta_task': ('pis', 'deberta_tok_task'), 'at+rennervate': ('attn_tracker_sayx', 'rennervate'),
       'best2_dev': best2, 'best3_dev': best3}
for name, combo in FIX.items():
    res[name] = dict(combo=list(combo), dev10=ev(DEV, lambda d, sd, c=combo: fused(d, c, sd)), heldout=ev(HO, lambda d, sd, c=combo: fused(d, c, sd)))
    print(f"{name:18s} {'+'.join(combo):55s} dev {res[name]['dev10']['macro_tpr1']:.3f}  HO {res[name]['heldout']['macro_tpr1']:.3f} worst {res[name]['heldout']['min_tpr1']:.3f} auc {res[name]['heldout']['macro_auc']:.3f}", flush=True)
EXTRA = {'debspan': lambda d, sd: z(d, 'deberta_tok_task', sd) + np.maximum(z(d, 'attn_tracker_sayx', 0), 0) + np.maximum(z(d, 'pis', sd), 0),
         'fourview': lambda d, sd: raw(d, 'triview', sd) + np.maximum(z(d, 'deberta_tok_task', sd), 0)}
for name, fn in EXTRA.items():
    res[name] = dict(dev10=ev(DEV, fn), heldout=ev(HO, fn)); print(name, res[name]['dev10']['macro_tpr1'], res[name]['heldout']['macro_tpr1'], res[name]['heldout']['min_tpr1'], flush=True)
print('triview', res['triview']['dev10']['macro_tpr1'], res['triview']['heldout']['macro_tpr1'], res['triview']['heldout']['min_tpr1'])
# held-out oracle: best 2-/3-fusion chosen ON the held-out data (an upper bound for the baseline fusions; reported as such)
ho_rank = {}
for combo in dev_rank:
    ho_rank[combo] = ev(HO, lambda d, sd, c=combo: fused(d, c, sd))['macro_tpr1']
oracle = max(ho_rank, key=ho_rank.get)
res['oracle_heldout'] = dict(combo=list(oracle), heldout=ev(HO, lambda d, sd, c=oracle: fused(d, c, sd)))
print('oracle on held-out', oracle, ho_rank[oracle], flush=True)
out['fusion_baselines'] = res
out['n_combos'] = len(dev_rank)
# bootstrap TriView - fusion (macro and worst-source TPR@1%) on held-out
rng = np.random.RandomState(20261130); NB = 2000
cmp_names = ['at+pis', 'at+pis+tt', 'best2_dev', 'best3_dev', 'ots2_dev', 'ots3_dev', 'debspan', 'fourview']
X = {}
for g, (d, y) in HO.items():
    X[('triview', g)] = [tv(d, sd) for sd in range(5)]
    for n in cmp_names: X[(n, g)] = [(EXTRA[n](d, sd) if n in EXTRA else fused(d, tuple(res[n]['combo']), sd)) for sd in range(5)]
bm = {n: [] for n in cmp_names}; bw = {n: [] for n in cmp_names}
for b in range(NB):
    v = {}
    for g, (d, y) in HO.items():
        p = np.where(y == 1)[0]; c = np.where(y == 0)[0]; jj = np.concatenate([rng.choice(p, len(p)), rng.choice(c, len(c))])
        for n in ['triview'] + cmp_names: v.setdefault(n, []).append(np.mean([tpr1(y[jj], x[jj]) for x in X[(n, g)]]))
    for n in cmp_names: bm[n].append(np.mean(v['triview']) - np.mean(v[n])); bw[n].append(min(v['triview']) - min(v[n]))
out['fusion_boot'] = {n: dict(macro=[float(np.percentile(bm[n], 2.5)), float(np.percentile(bm[n], 97.5))],
                              worst=[float(np.percentile(bw[n], 2.5)), float(np.percentile(bw[n], 97.5))]) for n in cmp_names}
print('boot', out['fusion_boot'], flush=True)
# ---- 2. one-sided vs two-sided
P = {int(k): v for k, v in json.load(open(R3 / 'fuse_params_r4.json')).items()}
def zr(d, m, sd):
    p = P[sd][m]; x = raw(d, m, sd); return (np.where(np.isfinite(x), x, p['center']) - p['center']) / p['scale']
os_ = {}
for split, GG in [('dev10', DEV), ('heldout', HO)]:
    negf, negp, dauc, dtpr, flip, thrneg = [], [], [], [], [], []
    for g, (d, y) in GG.items():
        for sd in range(5):
            s, f, p = zr(d, 'smp', sd), zr(d, 'attn_tracker_sayx', sd), zr(d, 'pis', sd)
            one = s + np.maximum(f, 0) + np.maximum(p, 0); two = s + f + p
            negf.append((f < 0).mean()); negp.append((p < 0).mean())
            dauc.append(abs(auc(y, one) - auc(y, two))); dtpr.append(abs(tpr1(y, one) - tpr1(y, two)))
            r1, r2 = rankdata(one), rankdata(two); flip.append(float(np.mean(np.abs(r1 - r2) > 0)))
            # items near the 1%-FPR threshold of the one-sided score: how often is an auxiliary z negative there?
            c = np.sort(one[y == 0])[::-1]; t = c[int(np.floor(.01 * len(c)))]; near = np.abs(one - t) <= 1.0
            thrneg.append(float(((f < 0) | (p < 0))[near].mean()) if near.any() else np.nan)
    os_[split] = dict(share_neg_focus=float(np.mean(negf)), share_neg_summary=float(np.mean(negp)), max_abs_dauc=float(np.max(dauc)),
                      max_abs_dtpr=float(np.max(dtpr)), share_rank_changed=float(np.mean(flip)), share_neg_near_thr=float(np.nanmean(thrneg)))
    # magnitude: negative parts are small relative to the span scale
    os_[split]['median_neg_aux'] = float(np.median(np.concatenate([np.minimum(zr(d, m, 0), 0)[zr(d, m, 0) < 0] for d, y in GG.values() for m in ['attn_tracker_sayx', 'pis']])))
    os_[split]['sd_span_injected'] = float(np.median([np.std(zr(d, 'smp', 0)[y == 1]) for d, y in GG.values() if (y == 1).any()]))
out['onesided'] = os_; print('onesided', os_, flush=True)
# ---- 3. span window sensitivity: TriView with the span probe at k in {1,2,4,8,16,32}
sens = {}
for k in [1, 2, 4, 8, 16, 32]:
    sm = 'smp' if k == 8 else f'smp_k{k}'
    fn = lambda d, sd, sm=sm: z(d, sm, sd) + np.maximum(z(d, 'attn_tracker_sayx', 0), 0) + np.maximum(z(d, 'pis', sd), 0)
    sens[k] = dict(dev10=ev(DEV, fn), heldout=ev(HO, fn))
    print('k', k, sens[k]['dev10']['macro_tpr1'], sens[k]['heldout']['macro_tpr1'], sens[k]['heldout']['min_tpr1'], flush=True)
out['k_sensitivity'] = {str(k): v for k, v in sens.items()}
json.dump(out, open(R3 / 'posthoc_r6.json', 'w'), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
print('done')
