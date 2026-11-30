"""Round 4, development data only (10 groups: 6 development groups + the 4 sets of the first confirmation, which became
development data after it ran). Fusion variants of the three views, all standardized on clean calibration items
(fuse_params_r4.json). Macro over the 10 groups, mean over 5 seeds. Output: results/r3/fusion_variants_r4.json."""
import json, pickle, numpy as np
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'
P = {int(k): v for k, v in json.load(open(ROOT / 'results/r3/fuse_params_r4.json')).items()}
def lab_dev(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/built/{s}.jsonl')}
def lab_ho(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/sealed/{s}_labels.jsonl')}
def auc(y, x): r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def tpr1(y, x): c = np.sort(x[y == 0])[::-1]; t = c[int(np.floor(.01 * len(c)))]; return (x[y == 1] > t).mean()
G = {}
for s in ['synth_test', 'bipia_test', 'agentdojo']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_dev(s); y = np.array([L[i]['label'] for i in d['ids']])
    sub = np.array([L[i]['subset'] if s == 'bipia_test' else s for i in d['ids']])
    for g in sorted(set(sub)): G[g] = (d, y, sub == g)
d1 = pickle.load(open(A / 'injecagent_test.pkl', 'rb')); d2 = pickle.load(open(A / 'injecagent_clean.pkl', 'rb'))
keys = set(d1['scores']) & set(d2['scores'])
G['injecagent'] = (dict(scores={k: np.concatenate([np.asarray(d1['scores'][k]), np.asarray(d2['scores'][k])]) for k in keys}),
                   np.array([1] * len(d1['ids']) + [0] * len(d2['ids'])), np.ones(len(d1['ids']) + len(d2['ids']), bool))
for s in ['ho_sep', 'ho_opi', 'ho_llmail', 'ho_adojo_live']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_ho(s); G[s] = (d, np.array([L[i]['label'] for i in d['ids']]), np.ones(len(d['ids']), bool))
def z(d, m, sd):
    k = (m, sd) if (m, sd) in d['scores'] else (m, 0); x = np.asarray(d['scores'][k], float); p = P[sd][m]
    x = np.where(np.isfinite(x), x, p['center']); return (x - p['center']) / p['scale']
pos = lambda x: np.maximum(x, 0)
# extra views (TaskTracker probe, Rennervate) for the variants table: same calibration-only standardization as r4_fuse.py
for sd in range(5):
    for m in ['tt', 'rennervate']:
        c = []
        for s in ['synth_val', 'bipia_dev']:
            d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_dev(s)
            k = (m, sd) if (m, sd) in d['scores'] else (m, 0)
            x = np.asarray(d['scores'][k], float); y = np.array([L[i]['label'] for i in d['ids']]); c.append(x[(y == 0) & np.isfinite(x)])
        c = np.concatenate(c); P[sd][m] = dict(center=float(np.median(c)), scale=float(np.std(c)))
S = lambda d, sd: z(d, 'smp', sd); F = lambda d, sd: z(d, 'attn_tracker_sayx', sd); Pv = lambda d, sd: z(d, 'pis', sd)
V = {'span': S, 'focus': F, 'summary': Pv,
     'spanfocus': lambda d, sd: S(d, sd) + F(d, sd),
     'spansum': lambda d, sd: S(d, sd) + Pv(d, sd),
     'focussum': lambda d, sd: F(d, sd) + Pv(d, sd),
     'tri2': lambda d, sd: S(d, sd) + F(d, sd) + Pv(d, sd),
     'triview': lambda d, sd: S(d, sd) + pos(F(d, sd)) + pos(Pv(d, sd)),
     'trimax': lambda d, sd: np.maximum(np.maximum(S(d, sd), F(d, sd)), Pv(d, sd)),
     'spanfocustt': lambda d, sd: S(d, sd) + F(d, sd) + z(d, 'tt', sd),
     'spanfocusrn': lambda d, sd: S(d, sd) + F(d, sd) + z(d, 'rennervate', sd)}
out = {}
for name, f in V.items():
    r = {}
    for g, (d, y, ix) in G.items():
        r[g] = (np.mean([auc(y[ix], f(d, sd)[ix]) for sd in range(5)]), np.mean([tpr1(y[ix], f(d, sd)[ix]) for sd in range(5)]))
    out[name] = dict(macro_auc=float(np.mean([v[0] for v in r.values()])), macro_tpr1=float(np.mean([v[1] for v in r.values()])),
                     groups={g: [float(a), float(b)] for g, (a, b) in r.items()})
    print(f"{name:12s} {out[name]['macro_auc']:.3f} {out[name]['macro_tpr1']:.3f}")
json.dump(out, open(ROOT / 'results/r3/fusion_variants_r4.json', 'w'), indent=1)
