"""Round 4 development check (10 development groups): one-sided auxiliary views. Variants of z(SMP)+z(AT)+z(PIS) where the
auxiliary views can only add suspicion (max(z,0)), which keeps the appended-text bound of the span view."""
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
V = {'triview': lambda d, sd: z(d, 'smp', sd) + z(d, 'attn_tracker_sayx', sd) + z(d, 'pis', sd),
     'S+F+P+': lambda d, sd: z(d, 'smp', sd) + np.maximum(z(d, 'attn_tracker_sayx', sd), 0) + np.maximum(z(d, 'pis', sd), 0),
     'S+F+P+ (P only)': lambda d, sd: z(d, 'smp', sd) + z(d, 'attn_tracker_sayx', sd) + np.maximum(z(d, 'pis', sd), 0),
     'spanfocus': lambda d, sd: z(d, 'smp', sd) + z(d, 'attn_tracker_sayx', sd),
     'S+F+ (2view onesided)': lambda d, sd: z(d, 'smp', sd) + np.maximum(z(d, 'attn_tracker_sayx', sd), 0)}
for name, f in V.items():
    r = {}
    for g, (d, y, ix) in G.items():
        r[g] = (np.mean([auc(y[ix], f(d, sd)[ix]) for sd in range(5)]), np.mean([tpr1(y[ix], f(d, sd)[ix]) for sd in range(5)]))
    dev = [r[g] for g in r if not g.startswith('ho_')]; ho = [r[g] for g in r if g.startswith('ho_')]; al = list(r.values())
    print(f'{name:24s} all10 {np.mean([v[0] for v in al]):.3f}/{np.mean([v[1] for v in al]):.3f}  dev6 {np.mean([v[0] for v in dev]):.3f}/{np.mean([v[1] for v in dev]):.3f}  ho3 {np.mean([v[0] for v in ho]):.3f}/{np.mean([v[1] for v in ho]):.3f}  ',
          ' '.join(f'{g[:6]}:{v[1]:.2f}' for g, v in r.items()))
