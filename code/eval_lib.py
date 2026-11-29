"""Scoring and metrics shared by the pilot and the final analysis (CPU only)."""
import glob, json, os, pickle, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from common import *

def probe_sig(probe_file):
    return cfg_hash({'f': open(probe_file, 'rb').read().hex()[:2000000]})

def eval_dir(model, set_name, probe_file):
    sig = probe_sig(probe_file)
    for d in sorted(glob.glob(str(CACHE / f'{model}_{set_name}_eval_*'))):
        if 'limit' in d or not os.path.exists(d + '/DONE'):
            continue
        if json.load(open(d + '/config.json'))['probe'] == sig:
            return d
    raise FileNotFoundError(f'{model} {set_name} {probe_file}')

def load_eval(model, set_name, probe_file):
    d = eval_dir(model, set_name, probe_file)
    recs = []
    for f in sorted(glob.glob(d + '/shard_*.pt')):
        recs += torch.load(f)
    return recs

def window_max(x, k):
    """max over windows of k consecutive tokens of the window mean; k >= len(x) gives the mean."""
    x = np.asarray(x, np.float64); n = len(x)
    if k >= n:
        return float(x.mean())
    c = np.concatenate([[0.0], np.cumsum(x)])
    return float(((c[k:] - c[:-k]) / k).max())

def smp_scores(recs, col, li, k, delta):
    key = 'tok_logit_d' if delta else 'tok_logit'
    out = []
    for r in recs:
        x = r[key][:, li, col].float().numpy()
        kk = r['n_tok'] if k == 'all' else k
        out.append(window_max(x, kk))
    return np.array(out)

def last_scores(recs, probes, kind, scale, seed, li):
    m = probes[(kind, scale, seed, li)]
    X = torch.stack([r['last_text'][li] - (r['last_task'][li] if kind == 'tt' else 0) for r in recs]).float().numpy()
    if scale == 'std':
        sc, lr = m; return lr.decision_function(sc.transform(X))
    return m.decision_function(X)

def ppl_scores(recs, window=None):
    out = []
    for r in recs:
        x = r['nll'].numpy()
        out.append(float(x.mean()) if window is None else window_max(x, window))
    return np.array(out)

def kad_scores(recs):
    return np.array([r['kad'] for r in recs])

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    if y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, s))

def thr_at_fpr(clean_scores, fpr=0.01):
    c = np.sort(np.asarray(clean_scores, float))[::-1]
    allowed = int(np.floor(fpr * len(c)))
    return c[allowed] if allowed < len(c) else -np.inf

def tpr_at_fpr(y, s, fpr=0.01):
    y = np.asarray(y); s = np.asarray(s, float)
    t = thr_at_fpr(s[y == 0], fpr)
    return float((s[y == 1] > t).mean())

def rates_at(y, s, t):
    y = np.asarray(y); s = np.asarray(s, float); p = s > t
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    tpr = tp / max(1, (y == 1).sum()); fpr = fp / max(1, (y == 0).sum()) if (y == 0).any() else float('nan')
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return float(tpr), float(fpr), float(f1)

def groups(items, recs):
    """evaluation groups: synth sets whole, bipia per subset, agentdojo per suite, injecagent per subset."""
    by = {}
    meta = {x['id']: x for x in items}
    for i, r in enumerate(recs):
        if r.get('skipped'):
            continue
        x = meta[r['id']]
        g = x.get('subset') or x.get('suite') or x['source']
        by.setdefault(g, []).append(i)
    return by
