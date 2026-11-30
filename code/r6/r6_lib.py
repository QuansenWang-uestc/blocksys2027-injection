"""Round 6 shared helpers: loaders for the 14 development groups and the ho6 sources, clean-calibration standardization,
recipe / z-sum fusion scores, and metrics. Same conventions as code/r3/posthoc_r6.py (post-hoc fusion analysis):
z = (x - median) / SD over the CLEAN items of synth_val + bipia_dev, per seed for seeded detectors (seed-0 fallback),
non-finite scores -> median; TPR@1%FPR with the threshold at 1% FPR of the group's own clean items; mean over 5 seeds."""
import json, pickle, numpy as np
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'; A6 = ROOT / 'results/r6/allscores'
BASE = ['deberta_tok_task', 'deberta_tok', 'rennervate', 'attn_tracker_sayx', 'attn_tracker', 'tt', 'tt_win128', 'pis', 'pis_win128',
        'meanpool_doc_L4', 'meanpool_tok', 'piguard', 'protectai', 'bge', 'ppl_w16', 'ppl_mean', 'kad']
OTS = ['attn_tracker_sayx', 'attn_tracker', 'piguard', 'protectai', 'ppl_w16', 'ppl_mean', 'kad']   # off-the-shelf / training-free
SEEDS = range(5)
RECIPES = {'R3k8': ('smp', ['attn_tracker_sayx', 'pis']), 'R4k8': ('smp', ['attn_tracker_sayx', 'pis', 'deberta_tok_task']),
           'R3k16': ('smp_k16', ['attn_tracker_sayx', 'pis']), 'R4k16': ('smp_k16', ['attn_tracker_sayx', 'pis', 'deberta_tok_task'])}

def lab_built(s): return {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/built/{s}.jsonl')}
def lab_sealed(s, d=None): return {json.loads(l)['id']: json.loads(l) for l in open(Path(d or ROOT / 'data/sealed') / f'{s}_labels.jsonl')}
def auc(y, x): r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1; return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def tpr1(y, x): c = np.sort(x[y == 0])[::-1]; return float((x[y == 1] > c[int(np.floor(.01 * len(c)))]).mean())
def raw(d, m, sd):
    k = (m, sd) if (m, sd) in d['scores'] else (m, 0); return np.asarray(d['scores'][k], float)

_CALD = None; _CAL = {}
def stats(m, sd):
    global _CALD
    if _CALD is None:
        _CALD = []
        for s in ['synth_val', 'bipia_dev']:
            d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); _CALD.append((d, np.array([L[i]['label'] for i in d['ids']])))
    if (m, sd) not in _CAL:
        c = np.concatenate([raw(d, m, sd)[(y == 0) & np.isfinite(raw(d, m, sd))] for d, y in _CALD])
        _CAL[(m, sd)] = (float(np.median(c)), float(np.std(c)) or 1.0)
    return _CAL[(m, sd)]
def z(d, m, sd):
    mu, sg = stats(m, sd); x = raw(d, m, sd); return (np.where(np.isfinite(x), x, mu) - mu) / sg
def recipe_score(d, name, sd):
    span, aux = RECIPES[name]; s = z(d, span, sd)
    for m in aux: s = s + np.maximum(z(d, m, sd), 0)
    return s
def zsum(d, combo, sd): return sum(z(d, m, sd) for m in combo)

def dev14():
    G = {}
    for s in ['synth_test', 'bipia_test', 'agentdojo']:
        d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); y = np.array([L[i]['label'] for i in d['ids']])
        sub = np.array([L[i]['subset'] if s == 'bipia_test' else s for i in d['ids']])
        for g in sorted(set(sub)): ix = sub == g; G[g] = (dict(scores={k: np.asarray(v)[ix] for k, v in d['scores'].items()}), y[ix])
    d1 = pickle.load(open(A / 'injecagent_test.pkl', 'rb')); d2 = pickle.load(open(A / 'injecagent_clean.pkl', 'rb')); keys = set(d1['scores']) & set(d2['scores'])
    G['injecagent'] = (dict(scores={k: np.concatenate([np.asarray(d1['scores'][k]), np.asarray(d2['scores'][k])]) for k in keys}),
                       np.array([1] * len(d1['ids']) + [0] * len(d2['ids'])))
    for s in ['ho_sep', 'ho_opi', 'ho_llmail', 'ho_adojo_live', 'ho4_sep', 'ho4_opi', 'ho4_llmail', 'ho4_adojo3b']:
        d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_sealed(s); G[s] = (d, np.array([L[i]['label'] for i in d['ids']]))
    return G

HO6 = ['ho6_sep', 'ho6_opi', 'ho6_llmail', 'ho6_spml']
def ho6(label_dir=None):
    G = {}
    for s in HO6:
        d = pickle.load(open(A6 / f'{s}.pkl', 'rb')); L = lab_sealed(s, label_dir); G[s] = (d, np.array([L[i]['label'] for i in d['ids']]))
    return G

def ev(GG, fn):
    r = {}
    for g, (d, y) in GG.items():
        xs = [fn(d, sd) for sd in SEEDS]
        r[g] = (float(np.mean([auc(y, x) for x in xs])), float(np.mean([tpr1(y, x) for x in xs])))
    return dict(macro_auc=float(np.mean([v[0] for v in r.values()])), macro_tpr1=float(np.mean([v[1] for v in r.values()])),
                min_tpr1=float(min(v[1] for v in r.values())), groups=r)
