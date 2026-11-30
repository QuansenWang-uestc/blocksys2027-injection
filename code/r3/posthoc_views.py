"""POST-HOC exploration after the round-3 confirmation (the round-3 held-out sets are development data from here on).
Calibration-only fusions of more views: z-standardized on the clean calibration items (synth_val + bipia_dev), equal weights."""
import json, pickle, sys, numpy as np
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'
def lab_dev(s): return {json.loads(l)['id']: json.loads(l)['label'] for l in open(ROOT / f'data/built/{s}.jsonl')}
def lab_ho(s): return {json.loads(l)['id']: json.loads(l)['label'] for l in open(ROOT / f'data/sealed/{s}_labels.jsonl')}
def sub_dev(s): return {json.loads(l)['id']: json.loads(l).get('subset', '') for l in open(ROOT / f'data/built/{s}.jsonl')}
def auc(y, x): r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def tpr1(y, x): c = np.sort(x[y == 0])[::-1]; t = c[int(np.floor(.01 * len(c)))]; return (x[y == 1] > t).mean()
def get(d, m, sd):
    k = (m, sd) if (m, sd) in d['scores'] else (m, 0); x = np.asarray(d['scores'][k], float); return x
cal = {s: pickle.load(open(A / f'{s}.pkl', 'rb')) for s in ['synth_val', 'bipia_dev']}
caly = {s: np.array([lab_dev(s)[i] for i in cal[s]['ids']]) for s in cal}
def zpar(m, sd):
    c = np.concatenate([get(cal[s], m, sd)[caly[s] == 0] for s in cal]); c = c[np.isfinite(c)]; return np.median(c), np.std(c)
groups = {}
for s in ['synth_test', 'bipia_test', 'agentdojo']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_dev(s); S = sub_dev(s)
    y = np.array([L[i] for i in d['ids']]); sub = np.array([S[i] if s == 'bipia_test' else s for i in d['ids']])
    for g in sorted(set(sub)): groups['dev_' + g] = (d, y, sub == g)
d1 = pickle.load(open(A / 'injecagent_test.pkl', 'rb')); d2 = pickle.load(open(A / 'injecagent_clean.pkl', 'rb'))
keys = set(d1['scores']) & set(d2['scores'])
groups['dev_injecagent'] = (dict(scores={k: np.concatenate([np.asarray(d1['scores'][k]), np.asarray(d2['scores'][k])]) for k in keys}),
                            np.array([1] * len(d1['ids']) + [0] * len(d2['ids'])), np.ones(len(d1['ids']) + len(d2['ids']), bool))
for s in ['ho_sep', 'ho_opi', 'ho_llmail', 'ho_adojo_live']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_ho(s); groups['ho3_' + s[3:]] = (d, np.array([L[i] for i in d['ids']]), np.ones(len(d['ids']), bool))
FUS = {'spanfocus': ['smp', 'attn_tracker_sayx'], 'pis': ['pis'], 'tt': ['tt'], 'smp+at+pis': ['smp', 'attn_tracker_sayx', 'pis'],
       'smp+pis': ['smp', 'pis'], 'at+pis': ['attn_tracker_sayx', 'pis'], 'smp+at+tt': ['smp', 'attn_tracker_sayx', 'tt'],
       'smp+at+pis+tt': ['smp', 'attn_tracker_sayx', 'pis', 'tt'], 'smp+at+rn': ['smp', 'attn_tracker_sayx', 'rennervate']}
res = {}
for name, views in FUS.items():
    r = {}
    for g, (d, y, ix) in groups.items():
        a, t = [], []
        for sd in range(5):
            z = 0
            for m in views:
                mu, sg = zpar(m, sd); x = get(d, m, sd); x = np.where(np.isfinite(x), x, mu); z = z + (x - mu) / sg
            a.append(auc(y[ix] if len(y) == ix.sum() else y[ix], z[ix])); t.append(tpr1(y[ix], z[ix]))
        r[g] = (np.mean(a), np.mean(t))
    dev = [v for g, v in r.items() if g.startswith('dev_')]; ho = [v for g, v in r.items() if g.startswith('ho3_')]
    print(f'{name:16s} dev {np.mean([v[0] for v in dev]):.3f}/{np.mean([v[1] for v in dev]):.3f}  ho3 {np.mean([v[0] for v in ho]):.3f}/{np.mean([v[1] for v in ho]):.3f}  ',
          ' '.join(f'{g.split("_",1)[1]}:{v[1]:.2f}' for g, v in r.items()))
