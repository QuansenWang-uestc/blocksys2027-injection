"""Round 8: benign-text dilution (development, synthetic): synth_test and its versions with 100/400/1600 benign words appended
to every item. Per-source calibration as in the paper: threshold = 1%-FPR point of the CLEAN, UNPADDED synth_test items
(the source's normal outputs); TPR on padded injected items, FPR on padded clean items. Mean over 5 seeds.
Optional chunked scores from results/r8/chunk/<set>.pkl (code/r8/chunk_score.py). -> results/r8/dilution_r8.json"""
import json, sys, pickle
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
from r7_lib import *
SETS = [(0, 'synth_test'), (100, 'synth_test_suf100'), (400, 'synth_test_suf400'), (1600, 'synth_test_suf1600')]
def load(s):
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); return d, np.array([L[i]['label'] for i in d['ids']])
M = {'twintrace': twintrace, 'at': lambda d, sd: z(d, 'attn_tracker_sayx', sd), 'pis': lambda d, sd: z(d, 'pis', sd),
     'triview': lambda d, sd: recipe_score(d, 'R3k8', sd)}
import chunk_lib
M.update(chunk_lib.methods())
D = {L: load(s) for L, s in SETS}
for L, s in SETS: chunk_lib.attach(D[L][0], s)
out = {}
for k, f in M.items():
    if not all(chunk_lib.has(D[L][0], k) for L, _ in SETS): continue
    d0, y0 = D[0]; r = {}
    for L, s in SETS:
        d, y = D[L]; t, fp, au, lm = [], [], [], []
        for sd in SEEDS:
            x0 = f(d0, sd); c = np.sort(x0[y0 == 0])[::-1]; thr = c[int(np.floor(.01 * len(c)))]
            x = f(d, sd); t.append(float((x[y == 1] > thr).mean())); fp.append(float((x[y == 0] > thr).mean())); au.append(auc(y, x)); lm.append(tpr1(y, x))
        r[L] = dict(tpr=float(np.mean(t)), fpr=float(np.mean(fp)), auc=float(np.mean(au)), tpr_lm=float(np.mean(lm)))
    out[k] = r; print(k.ljust(16), ' '.join(f"{L}:{v['tpr']:.3f}/{v['fpr']:.3f}/lm{v['tpr_lm']:.3f}" for L, v in r.items()))
json.dump(out, open(ROOT / 'results/r8/dilution_r8.json', 'w'), indent=1)
