"""Chunked TwinTrace helpers: results/r8/chunk/<set>.pkl = {'W': {id: {'at': [n_chunks], 'pis': {seed: [n_chunks]}}}} for items longer
than W data tokens; shorter items keep their single-pass scores (one chunk = the whole input, identical prompt)."""
import pickle, numpy as np
from pathlib import Path
import r7_lib as R
CH = R.ROOT / 'results/r8/chunk'
WS = [256, 512]
def attach(d, s):
    f = CH / f'{s}.pkl'
    d['chunk'] = pickle.load(open(f, 'rb')) if f.exists() else {}
def has(d, k):
    if not k.startswith('twc'): return True
    return int(k.split('_')[1]) in d.get('chunk', {})
def twc(d, sd, W):
    mu_a, sg_a = R.stats('attn_tracker_sayx', sd); mu_p, sg_p = R.stats('pis', sd)
    base = R.twintrace(d, sd).copy(); C = d['chunk'][W]
    for i, iid in enumerate(d['ids']):
        if iid in C:
            a = (np.asarray(C[iid]['at']) - mu_a) / sg_a; p = (np.asarray(C[iid]['pis'][sd if sd in C[iid]['pis'] else 0]) - mu_p) / sg_p
            base[i] = max(base[i], float((a + p).max()))
    return base
def methods(): return {f'twc_{W}': (lambda d, sd, W=W: twc(d, sd, W)) for W in WS}
