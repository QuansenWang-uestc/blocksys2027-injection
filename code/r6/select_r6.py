"""Round 6 selection on the 14 development groups ONLY (no ho6 data): recipe (rule in results/r6/prespec_r6_draft.md), B*,
OTS-2 / OTS-3 (best z-sum fusions of off-the-shelf detectors) and ALL-3 (best 3-fusion of all 17 baselines).
Ranking: macro TPR@1%FPR; recipe tie-break (< 0.001) worst group; comparator ties by macro AUC. -> results/r6/selection_r6.json"""
import json, itertools, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from r6_lib import *
G = dev14(); out = dict(groups=list(G), recipes={}, singles={}, ots={}, all3={})
for n in RECIPES: out['recipes'][n] = ev(G, lambda d, sd, n=n: recipe_score(d, n, sd)); print(n, round(out['recipes'][n]['macro_tpr1'], 4), round(out['recipes'][n]['min_tpr1'], 4), flush=True)
best = max(out['recipes'].values(), key=lambda r: r['macro_tpr1'])['macro_tpr1']
cand = [n for n in RECIPES if best - out['recipes'][n]['macro_tpr1'] < 0.001]
out['recipe'] = max(cand, key=lambda n: out['recipes'][n]['min_tpr1'])
for m in BASE: out['singles'][m] = ev(G, lambda d, sd, m=m: z(d, m, sd))
key = lambda r: (r['macro_tpr1'], r['macro_auc'])
out['bstar'] = max(BASE, key=lambda m: key(out['singles'][m]))
for r_ in (2, 3):
    for c in itertools.combinations(OTS, r_): out['ots']['+'.join(c)] = ev(G, lambda d, sd, c=c: zsum(d, c, sd))
for c in itertools.combinations(BASE, 3): out['all3']['+'.join(c)] = ev(G, lambda d, sd, c=c: zsum(d, c, sd))
out['ots2'] = max((c for c in out['ots'] if c.count('+') == 1), key=lambda c: key(out['ots'][c]))
out['ots3'] = max((c for c in out['ots'] if c.count('+') == 2), key=lambda c: key(out['ots'][c]))
out['all3_best'] = max(out['all3'], key=lambda c: key(out['all3'][c]))
for k in ['recipe', 'bstar', 'ots2', 'ots3', 'all3_best']: print(k, out[k], flush=True)
json.dump(out, open(ROOT / 'results/r6/selection_r6.json', 'w'), indent=1)
