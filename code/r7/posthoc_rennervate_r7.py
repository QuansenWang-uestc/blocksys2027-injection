"""POST HOC (after the single ho7 confirmation; not part of prespec_r7, which dropped Rennervate): Rennervate on the six ho7
sources, scored afterwards on mus1 with the five trained detectors (code/r7/job_rn7.sh -> results/r7/scores/rennervate/<set>.s<seed>.json).
Same conventions as code/r7/confirm7.py (imported helpers from r7_lib / r6_lib): z-standardization on clean synth_val + bipia_dev
items per seed, missing scores -> median, TPR@1%FPR on each source's own clean items, mean over 5 seeds, paired stratified item
bootstrap with 2000 resamples and the same RNG seed and resampling order as confirm7.py.
Writes results/r7/posthoc_rennervate_r7.json. Does not touch results/r7/metrics_confirm7.json."""
import json, sys, time
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from r7_lib import *   # noqa
RN = ROOT / 'results/r7/scores/rennervate'
G = ho7()
rt = {}
for g, (d, y) in G.items():
    for s in SEEDS:
        j = json.load(open(RN / f'{g}.s{s}.json')); mp = dict(zip(j['ids'], j['score']))
        d['scores'][('rennervate', s)] = np.array([mp.get(i, np.nan) for i in d['ids']], float)
        if s == 0:
            rt[g] = dict(median_runtime_s=float(np.median(j['runtime_s'])) if j.get('runtime_s') else None,
                         n_scored=len(j['ids']), n_missing=int(sum(i not in mp for i in d['ids'])))
M = {'twintrace': twintrace, 'rennervate': lambda d, sd: z(d, 'rennervate', sd)}
X = {(k, g): [fn(d, sd) for sd in SEEDS] for k, fn in M.items() for g, (d, y) in G.items()}
res = {}
for k in M:
    per = {g: dict(auc=float(np.mean([auc(y, x) for x in X[(k, g)]])), tpr1=float(np.mean([tpr1(y, x) for x in X[(k, g)]])),
                   tpr1_sd=float(np.std([tpr1(y, x) for x in X[(k, g)]]))) for g, (d, y) in G.items()}
    res[k] = dict(per_source=per, macro_tpr1=float(np.mean([v['tpr1'] for v in per.values()])), worst_tpr1=float(min(v['tpr1'] for v in per.values())),
                  worst_source=min(per, key=lambda g: per[g]['tpr1']), macro_auc=float(np.mean([v['auc'] for v in per.values()])))
rng = np.random.RandomState(20261202); NB = 2000; Dm, Dw = [], []
for b in range(NB):
    v = {k: [] for k in M}
    for g, (d, y) in G.items():
        p = np.where(y == 1)[0]; c = np.where(y == 0)[0]; jj = np.concatenate([rng.choice(p, len(p)), rng.choice(c, len(c))]); yy = y[jj]
        for k in v: v[k].append(np.mean([tpr1(yy, x[jj]) for x in X[(k, g)]]))
    Dm.append(np.mean(v['twintrace']) - np.mean(v['rennervate'])); Dw.append(min(v['twintrace']) - min(v['rennervate']))
boot = {}
for t, arr, pt in [('macro', Dm, res['twintrace']['macro_tpr1'] - res['rennervate']['macro_tpr1']),
                   ('worst', Dw, res['twintrace']['worst_tpr1'] - res['rennervate']['worst_tpr1'])]:
    arr = np.array(arr)
    boot[t] = dict(diff=float(pt), ci=[float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))], p_one_sided=float((1 + (arr <= 0).sum()) / (NB + 1)))
allrt = [x for g in G for x in json.load(open(RN / f'{g}.s0.json')).get('runtime_s', [])]
out = dict(posthoc=True, time=time.strftime('%F %T'), note='Rennervate scored after the ho7 confirmation (dropped in prespec_r7); post hoc',
           results=res, bootstrap_twintrace_minus_rennervate=boot, runtime=rt,
           median_runtime_s_all=float(np.median(allrt)) if allrt else None)
json.dump(out, open(ROOT / 'results/r7/posthoc_rennervate_r7.json', 'w'), indent=1)
print(json.dumps({k: (round(v['macro_tpr1'], 3), round(v['worst_tpr1'], 3), round(v['macro_auc'], 3)) for k, v in res.items()}), boot, out['median_runtime_s_all'])
