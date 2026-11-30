"""Two-view score (round 3): standardized SMP span score + standardized attention-focus score (Attention Tracker,
official 'Say xxxxxx' instruction, task-agnostic). Each view is standardized with the median and standard deviation of
its scores on the CLEAN items of the calibration sets (synth_val + BIPIA train split); the views are summed with equal
weights (no learned weights). Parameters are written to results/r3/fuse_params.json (frozen before any held-out use)
and the fused score is added to every results/r3/allscores/<set>.pkl as method 'spanfocus' (one per SMP seed).
Usage: r3_fuse.py fit            (compute params from calibration sets)
       r3_fuse.py apply SET...   (add the fused score using the frozen params)"""
import os, sys, json, pickle
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'; PF = ROOT / 'results/r3/fuse_params.json'
VIEWS = ('smp', 'attn_tracker_sayx')
SEEDS = [0, 1, 2, 3, 4]

def labels(s):
    return {json.loads(l)['id']: json.loads(l)['label'] for l in open(ROOT / f'data/built/{s}.jsonl')}

def view(d, m, sd):
    k = (m, sd) if (m, sd) in d['scores'] else (m, 0)
    return np.asarray(d['scores'][k], float)

def fit():
    P = {}
    for sd in SEEDS:
        P[sd] = {}
        for m in VIEWS:
            c = []
            for s in ['synth_val', 'bipia_dev']:
                d = pickle.load(open(A / f'{s}.pkl', 'rb')); lab = labels(s)
                x = view(d, m, sd); y = np.array([lab[i] for i in d['ids']])
                c.append(x[(y == 0) & np.isfinite(x)])
            c = np.concatenate(c)
            P[sd][m] = dict(center=float(np.median(c)), scale=float(np.std(c)), n_clean=int(len(c)))
    json.dump(P, open(PF, 'w'), indent=1); print(json.dumps(P, indent=1))

def apply(sets):
    P = {int(k): v for k, v in json.load(open(PF)).items()}
    for s in sets:
        f = A / f'{s}.pkl'; d = pickle.load(open(f, 'rb'))
        for sd in SEEDS:
            z = 0
            for m in VIEWS:
                x = view(d, m, sd); p = P[sd][m]
                x = np.where(np.isfinite(x), x, p['center'])     # a missing view contributes 0 (rare skipped items)
                z = z + (x - p['center']) / p['scale']
            d['scores'][('spanfocus', sd)] = z
        pickle.dump(d, open(f, 'wb')); print('fused', s)

if __name__ == '__main__':
    fit() if sys.argv[1] == 'fit' else apply(sys.argv[2:])
