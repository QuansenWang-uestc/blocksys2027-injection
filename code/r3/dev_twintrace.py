"""Development evidence for TwinTrace = z(Attention Tracker) + z(PIShield-style probe) on all development data
(10 development groups, the four sources of each of the three earlier confirmations = 22 groups), against single detectors and
the multi-view monitors explored before (TriView, TriView+T) and other fusions; plus benign padding on the synthetic test set.
Uses code/r6/r6_lib.py conventions (clean-calibration z, per-source 1%-FPR threshold, mean over seeds). Output results/r3/dev_twintrace.json"""
import sys, json, pickle, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'code/r6'))
from r6_lib import *
G = dev14()
for g, (d, y) in ho6().items(): G[g] = (d, y)
M = {'twintrace': lambda d, sd: zsum(d, ('attn_tracker_sayx', 'pis'), sd), 'triview': lambda d, sd: recipe_score(d, 'R3k8', sd),
     'triviewT': lambda d, sd: recipe_score(d, 'R4k8', sd), 'atpistt': lambda d, sd: zsum(d, ('attn_tracker_sayx', 'pis', 'tt'), sd),
     'nospan3': lambda d, sd: zsum(d, ('attn_tracker_sayx', 'pis', 'pis_win128'), sd), 'all3': lambda d, sd: zsum(d, ('deberta_tok_task', 'attn_tracker_sayx', 'pis'), sd),
     'ots2': lambda d, sd: zsum(d, ('attn_tracker_sayx', 'piguard'), sd), 'smp': lambda d, sd: z(d, 'smp', sd)}
for m in BASE: M[m] = (lambda d, sd, m=m: z(d, m, sd))
out = {'groups': list(G), 'methods': {}}
for k, fn in M.items():
    per = {}
    for g, (d, y) in G.items():
        xs = [fn(d, sd) for sd in SEEDS]; per[g] = dict(tpr1=float(np.mean([tpr1(y, x) for x in xs])), auc=float(np.mean([auc(y, x) for x in xs])))
    out['methods'][k] = dict(per=per, macro_tpr1=float(np.mean([v['tpr1'] for v in per.values()])), worst_tpr1=float(min(v['tpr1'] for v in per.values())),
                             macro_auc=float(np.mean([v['auc'] for v in per.values()])),
                             ho6_macro_tpr1=float(np.mean([per[g]['tpr1'] for g in HO6])), ho6_worst=float(min(per[g]['tpr1'] for g in HO6)))
# benign padding (synthetic test set with 0/100/400/1600 appended words): TPR and FPR at the development threshold (1% FPR on calibration clean items)
CAL = []
for s in ['synth_val', 'bipia_dev']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); CAL.append((d, np.array([L[i]['label'] for i in d['ids']])))
pad = {}
for L_, s in [(0, 'synth_test'), (100, 'synth_test_suf100'), (400, 'synth_test_suf400'), (1600, 'synth_test_suf1600')]:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); lab = lab_built(s); y = np.array([lab[i]['label'] for i in d['ids']]); pad[L_] = {}
    for k in ['twintrace', 'triview', 'attn_tracker_sayx', 'pis', 'tt', 'smp']:
        r = dict(tpr=[], fpr=[])
        for sd in SEEDS:
            c = np.sort(np.concatenate([M[k](dd, sd)[yy == 0] for dd, yy in CAL]))[::-1]; t = c[int(np.floor(.01 * len(c)))]
            x = M[k](d, sd); r['tpr'].append(float((x[y == 1] > t).mean())); r['fpr'].append(float((x[y == 0] > t).mean()))
        pad[L_][k] = {a: float(np.mean(b)) for a, b in r.items()}
out['padding'] = pad
json.dump(out, open(ROOT / 'results/r3/dev_twintrace.json', 'w'), indent=1)
for k in ['twintrace', 'triview', 'triviewT', 'atpistt', 'nospan3', 'all3', 'ots2', 'attn_tracker_sayx', 'pis', 'tt', 'rennervate', 'deberta_tok_task', 'piguard']:
    v = out['methods'][k]; print(f"{k:20s} dev22 macro {v['macro_tpr1']:.3f} worst {v['worst_tpr1']:.3f} auc {v['macro_auc']:.3f} | ho6 {v['ho6_macro_tpr1']:.3f}")
for L_ in pad: print(L_, {k: (round(v['tpr'], 3), round(v['fpr'], 3)) for k, v in pad[L_].items()})
