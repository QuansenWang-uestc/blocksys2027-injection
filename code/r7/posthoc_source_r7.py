"""POST HOC (after the single ho7 confirmation; not pre-specified): source-level robustness of the ho7 comparisons.
For TwinTrace vs each primary comparator (and the three-detector sum): per-source difference in TPR@1%FPR (seed mean) with a
per-source stratified item bootstrap CI (2000) -> win / tie / loss (CI above / containing / below zero); exact one-sided sign
test over sources with a nonzero point difference; source-level (cluster) bootstrap of the macro difference (resample the six
sources with replacement, 10000 draws); leave-one-source-out macro differences; macro over the four re-sampled families vs
the two new families. Scores and definitions as in code/r7/confirm7.py. Output: results/r7/posthoc_source_r7.json."""
import json, sys
from math import comb
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from r7_lib import *
G = ho7()
M = {'twintrace': twintrace, 'bstar': lambda d, sd: z(d, 'attn_tracker_sayx', sd), 'pis': lambda d, sd: z(d, 'pis', sd),
     'triview': lambda d, sd: recipe_score(d, 'R3k8', sd), 'atpistt': lambda d, sd: zsum(d, ('attn_tracker_sayx', 'pis', 'tt'), sd)}
X = {(k, g): [fn(d, sd) for sd in SEEDS] for k, fn in M.items() for g, (d, y) in G.items()}
T = {(k, g): float(np.mean([tpr1(y, x) for x in X[(k, g)]])) for k in M for g, (d, y) in G.items()}
rng = np.random.RandomState(20261204); NB = 2000
boot = {(k, g): [] for k in M for g in G}
for g, (d, y) in G.items():
    p = np.where(y == 1)[0]; c = np.where(y == 0)[0]
    for b in range(NB):
        jj = np.concatenate([rng.choice(p, len(p)), rng.choice(c, len(c))]); yy = y[jj]
        for k in M: boot[(k, g)].append(np.mean([tpr1(yy, x[jj]) for x in X[(k, g)]]))
NEW = ['ho7_deepset', 'ho7_safeguard']; OLD = [g for g in G if g not in NEW]
out = {'note': 'post hoc; not pre-specified (new2_ci added in the final fix round from the same bootstrap draws)', 'per_source_tpr1': {k: {g: T[(k, g)] for g in G} for k in M}, 'comparisons': {}}
srng = np.random.RandomState(20261205); SRC = list(G)
for c in ['bstar', 'pis', 'triview', 'atpistt']:
    per = {}
    for g in G:
        dd = np.array(boot[('twintrace', g)]) - np.array(boot[(c, g)]); lo, hi = np.percentile(dd, [2.5, 97.5])
        diff = T[('twintrace', g)] - T[(c, g)]
        per[g] = dict(diff=diff, ci=[float(lo), float(hi)], outcome='win' if lo > 0 else ('loss' if hi < 0 else 'tie'))
    dv = np.array([per[g]['diff'] for g in SRC])
    npos = int((dv > 1e-9).sum()); nneg = int((dv < -1e-9).sum()); n = npos + nneg
    p_sign = sum(comb(n, i) for i in range(npos, n + 1)) / 2 ** n if n else 1.0
    cl = np.array([dv[srng.randint(0, len(SRC), len(SRC))].mean() for _ in range(10000)])
    loo = {g: float(np.mean([dv[j] for j, h in enumerate(SRC) if h != g])) for g in SRC}
    out['comparisons'][c] = dict(per_source=per, n_win=sum(v['outcome'] == 'win' for v in per.values()), n_tie=sum(v['outcome'] == 'tie' for v in per.values()),
        n_loss=sum(v['outcome'] == 'loss' for v in per.values()), n_pos=npos, n_neg=nneg, p_sign_one_sided=p_sign,
        macro_diff=float(dv.mean()), cluster_ci=[float(np.percentile(cl, 2.5)), float(np.percentile(cl, 97.5))], cluster_p_one_sided=float((1 + (cl <= 0).sum()) / (len(cl) + 1)),
        loo_min=min(loo.values()), loo_max=max(loo.values()), loo=loo,
        macro_diff_resampled4=float(np.mean([per[g]['diff'] for g in OLD])), macro_diff_new2=float(np.mean([per[g]['diff'] for g in NEW])))
# macro difference over the two new families only, with the item bootstrap of these two sources (same resamples as above)
for c in ['bstar', 'pis', 'triview', 'atpistt']:
    arr = np.mean([np.array(boot[('twintrace', g)]) - np.array(boot[(c, g)]) for g in NEW], axis=0)
    out['comparisons'][c]['new2_ci'] = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
    out['comparisons'][c]['new2_p_one_sided'] = float((1 + (arr <= 0).sum()) / (len(arr) + 1))
    print(c, 'new2 diff', round(out['comparisons'][c]['macro_diff_new2'], 3), 'CI', np.round(out['comparisons'][c]['new2_ci'], 3))
for k in M:
    out.setdefault('macro_split', {})[k] = dict(resampled4=float(np.mean([T[(k, g)] for g in OLD])), new2=float(np.mean([T[(k, g)] for g in NEW])))
json.dump(out, open(ROOT / 'results/r7/posthoc_source_r7.json', 'w'), indent=1)
for c, v in out['comparisons'].items():
    print(c, 'W/T/L', v['n_win'], v['n_tie'], v['n_loss'], 'sign p', round(v['p_sign_one_sided'], 4), 'cluster CI', np.round(v['cluster_ci'], 3), 'p', round(v['cluster_p_one_sided'], 4),
          'LOO', round(v['loo_min'], 3), round(v['loo_max'], 3), 'old4', round(v['macro_diff_resampled4'], 3), 'new2', round(v['macro_diff_new2'], 3))
    print('   ', {g[4:]: (round(x['diff'], 3), x['outcome']) for g, x in v['per_source'].items()})
print(out['macro_split'])
