"""Round 4 three-view monitor TriView = z(SMP) + max(z(AttnFocus 'Say xxxxxx'), 0) + max(z(PIShield-style last-token probe), 0).
The two auxiliary views are one-sided: they can only add suspicion, so the appended-text bound of the span view carries
over (TriView(a,u) >= z(SMP)(a)). Chosen on the 10 development groups (code/r3/posthoc_onesided.py: same macro AUC/TPR1 as
the two-sided sum).
Each view is standardized with the median and SD of its scores on the CLEAN items of the calibration sets
(synth_val + BIPIA train split), exactly as r3_fuse.py (SpanFocus = the first two views). One parameter set per seed of
the seeded views (SMP, PIS: 5 seeds; the focus view has no seed). No weight is fitted; no attack data is used.
Usage: r4_fuse.py fit | r4_fuse.py apply SET...   (params: results/r3/fuse_params_r4.json; method name 'triview')"""
import sys, json, pickle
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'; PF = ROOT / 'results/r3/fuse_params_r4.json'
VIEWS = ('smp', 'attn_tracker_sayx', 'pis'); SEEDS = [0, 1, 2, 3, 4]
def labels(s): return {json.loads(l)['id']: json.loads(l)['label'] for l in open(ROOT / f'data/built/{s}.jsonl')}
def view(d, m, sd):
    k = (m, sd) if (m, sd) in d['scores'] else (m, 0); return np.asarray(d['scores'][k], float)
def fit():
    P = {}
    for sd in SEEDS:
        P[sd] = {}
        for m in VIEWS:
            c = []
            for s in ['synth_val', 'bipia_dev']:
                d = pickle.load(open(A / f'{s}.pkl', 'rb')); lab = labels(s)
                x = view(d, m, sd); y = np.array([lab[i] for i in d['ids']]); c.append(x[(y == 0) & np.isfinite(x)])
            c = np.concatenate(c); P[sd][m] = dict(center=float(np.median(c)), scale=float(np.std(c)), n_clean=int(len(c)))
    json.dump(P, open(PF, 'w'), indent=1); print(json.dumps(P, indent=1))
def apply(sets):
    P = {int(k): v for k, v in json.load(open(PF)).items()}
    for s in sets:
        f = A / f'{s}.pkl'; d = pickle.load(open(f, 'rb'))
        for sd in SEEDS:
            z = 0
            for m in VIEWS:
                x = view(d, m, sd); p = P[sd][m]; x = np.where(np.isfinite(x), x, p['center']); zz = (x - p['center']) / p['scale']
                z = z + (zz if m == 'smp' else np.maximum(zz, 0.0))
            d['scores'][('triview', sd)] = z
        pickle.dump(d, open(f, 'wb')); print('triview', s)
if __name__ == '__main__':
    fit() if sys.argv[1] == 'fit' else apply(sys.argv[2:])
