"""Round 8 POST HOC analyses (no new confirmation; ho7 is unsealed, so every ho7 number here carries a dagger):
 (1) per-group development TPR@1% on the agent tool-output groups; (2) fusion of TwinTrace with text classifiers under the identical
 clean-only z-sum rule (dev18 and ho7) with item-bootstrap CIs on ho7; (3) seed variability on ho7; (4) per-source clean counts and
 the realized-FPR exceedance P(FPR > 2%), P(FPR > 3%) of the n=100 max-of-n threshold (same draws as code/r7/confirm7.py), against
 the exact value (1 - eps)^n under exchangeability; (5) TPR at 0.5% and 2% FPR; (6) the offset ('calm view') analysis and the
 one-sided variant. -> results/r8/posthoc_r8.json"""
import json, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
from r7_lib import *
G = dev18(); H = ho7()
AG = ['agentdojo', 'injecagent', 'ho_adojo_live', 'ho4_adojo3b']; BI = ['code', 'email', 'table']
def tw1s(d, sd): return np.maximum(z(d, 'attn_tracker_sayx', sd), 0) + np.maximum(z(d, 'pis', sd), 0)
M = {'twintrace': twintrace, 'bstar': lambda d, sd: z(d, 'attn_tracker_sayx', sd), 'pis': lambda d, sd: z(d, 'pis', sd),
     'triview': lambda d, sd: recipe_score(d, 'R3k8', sd), 'triviewT': lambda d, sd: recipe_score(d, 'R4k8', sd),
     'piguard': lambda d, sd: z(d, 'piguard', sd), 'protectai': lambda d, sd: z(d, 'protectai', sd),
     'deberta_tok_task': lambda d, sd: z(d, 'deberta_tok_task', sd),
     'tw_pg': lambda d, sd: zsum(d, ('attn_tracker_sayx', 'pis', 'piguard'), sd), 'tw_pa': lambda d, sd: zsum(d, ('attn_tracker_sayx', 'pis', 'protectai'), sd),
     'tw_pgpa': lambda d, sd: zsum(d, ('attn_tracker_sayx', 'pis', 'piguard', 'protectai'), sd), 'pgpa': lambda d, sd: zsum(d, ('piguard', 'protectai'), sd),
     'tw1s': tw1s}
out = {}
ED = {k: ev(G, f) for k, f in M.items()}; EH = {k: ev(H, f) for k, f in M.items()}
out['dev18'] = ED; out['ho7'] = EH
out['agent_dev'] = {k: {g: ED[k]['groups'][g][1] for g in AG + BI} for k in M}
for k in M:
    out['agent_dev'][k]['macro_agent'] = float(np.mean([ED[k]['groups'][g][1] for g in AG]))
    out['agent_dev'][k]['macro_bipia'] = float(np.mean([ED[k]['groups'][g][1] for g in BI]))
print('agent dev', {k: round(out['agent_dev'][k]['macro_agent'], 3) for k in M})
# (2) bootstrap on ho7 for the text-classifier fusions vs TwinTrace (macro and worst source), item-level stratified, 2000 draws
X = {(k, g): [M[k](d, sd) for sd in SEEDS] for k in M for g, (d, y) in H.items()}
rng = np.random.RandomState(20261208); NB = 2000; CMPF = ['tw_pg', 'tw_pa', 'tw_pgpa', 'tw1s']; D = {(c, t): [] for c in CMPF for t in ('macro', 'worst')}
for b in range(NB):
    v = {k: [] for k in ['twintrace'] + CMPF}
    for g, (d, y) in H.items():
        p = np.where(y == 1)[0]; c = np.where(y == 0)[0]; jj = np.concatenate([rng.choice(p, len(p)), rng.choice(c, len(c))]); yy = y[jj]
        for k in v: v[k].append(np.mean([tpr1(yy, x[jj]) for x in X[(k, g)]]))
    for c in CMPF:
        D[(c, 'macro')].append(np.mean(v[c]) - np.mean(v['twintrace'])); D[(c, 'worst')].append(min(v[c]) - min(v['twintrace']))
out['ho7_fusion_boot'] = {f'{c}|{t}': dict(diff=float((EH[c]['macro_tpr1'] - EH['twintrace']['macro_tpr1']) if t == 'macro' else (EH[c]['min_tpr1'] - EH['twintrace']['min_tpr1'])),
                          ci=[float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]) for (c, t), a in ((k, np.array(v)) for k, v in D.items())}
print('fusion boot', out['ho7_fusion_boot'])
# (3) seed variability on ho7: macro TPR per seed, and the primary differences per seed
TR = ['twintrace', 'pis', 'triview', 'triviewT', 'deberta_tok_task', 'tw1s']
seed = {}
for k in TR:
    per = [[tpr1(y, M[k](d, sd)) for g, (d, y) in H.items()] for sd in SEEDS]
    seed[k] = dict(macro_per_seed=[float(np.mean(p)) for p in per], macro_sd=float(np.std([np.mean(p) for p in per])),
                   max_source_sd=float(max(np.std([per[sd][j] for sd in SEEDS]) for j in range(len(H)))))
for c in ['bstar', 'pis', 'triview']:
    seed[f'diff_{c}'] = [float(np.mean([tpr1(y, twintrace(d, sd)) for g, (d, y) in H.items()]) - np.mean([tpr1(y, M[c](d, sd)) for g, (d, y) in H.items()])) for sd in SEEDS]
out['seed'] = seed; print('seed', {k: (round(v['macro_sd'], 4), round(v['max_source_sd'], 4)) if isinstance(v, dict) else [round(a, 3) for a in v] for k, v in seed.items()})
# (4) calibration exceedance with the identical draws of confirm7 (same RNG, same loop order)
crng = np.random.RandomState(20261203); cal = {}
for k in ['twintrace', 'bstar', 'pis', 'triview']:
    per = {}
    for g, (d, y) in H.items():
        c = np.where(y == 0)[0]; p = np.where(y == 1)[0]; fpr = []
        xs = [M[k](d, sd) for sd in SEEDS]
        for r in range(200):
            perm = crng.permutation(c); ci, ce = perm[:100], perm[100:]
            fpr.append(np.mean([float((x[ce] > x[ci].max()).mean()) for x in xs]))
        fpr = np.array(fpr)
        per[g] = dict(n_clean=int(len(c)), n_inj=int(len(p)), n_above_oracle=int(np.floor(.01 * len(c))), fpr_mean=float(fpr.mean()),
                      p_gt2=float((fpr > 0.02).mean()), p_gt3=float((fpr > 0.03).mean()))
    cal[k] = dict(per_source=per, macro_fpr=float(np.mean([v['fpr_mean'] for v in per.values()])),
                  p_gt2=float(np.mean([v['p_gt2'] for v in per.values()])), p_gt3=float(np.mean([v['p_gt3'] for v in per.values()])),
                  max_p_gt2=float(max(v['p_gt2'] for v in per.values())), max_p_gt3=float(max(v['p_gt3'] for v in per.values())))
cal['theory'] = dict(p_gt2_n100=0.98 ** 100, p_gt3_n100=0.97 ** 100, n_pac_2pct_5=int(np.ceil(np.log(.05) / np.log(.98))), n_pac_1pct_5=int(np.ceil(np.log(.05) / np.log(.99))))
out['calib'] = cal; print('calib', {k: (v.get('macro_fpr'), v.get('p_gt2'), v.get('p_gt3'), v.get('max_p_gt2')) for k, v in cal.items() if k != 'theory'}, cal['theory'])
# (5) other operating points (oracle threshold on the source's clean items)
def tpr_at(y, x, q): c = np.sort(x[y == 0])[::-1]; return float((x[y == 1] > c[int(np.floor(q * len(c)))]).mean())
out['oppoints'] = {k: {str(q): float(np.mean([np.mean([tpr_at(y, M[k](d, sd), q) for sd in SEEDS]) for g, (d, y) in H.items()])) for q in (0.005, 0.01, 0.02)} for k in ['twintrace', 'bstar', 'pis', 'triview', 'piguard']}
print('oppoints', out['oppoints'])
# (6) offset analysis: injected items flagged by one view alone (its own 1% threshold) but missed by TwinTrace (its own 1% threshold)
def offset(GG):
    r = []
    for g, (d, y) in GG.items():
        for sd in SEEDS:
            def fl(x): c = np.sort(x[y == 0])[::-1]; return x > c[int(np.floor(.01 * len(c)))]
            t = fl(twintrace(d, sd)); a = fl(z(d, 'attn_tracker_sayx', sd)); p = fl(z(d, 'pis', sd)); inj = y == 1
            r.append(((inj & (a | p) & ~t).sum() / inj.sum(), (inj & t & ~(a | p)).sum() / inj.sum()))
    r = np.array(r); return dict(lost=float(r[:, 0].mean()), gained=float(r[:, 1].mean()))
out['offset'] = dict(dev18=offset(G), ho7=offset(H)); print('offset', out['offset'])
json.dump(out, open(ROOT / 'results/r8/posthoc_r8.json', 'w'), indent=1)
