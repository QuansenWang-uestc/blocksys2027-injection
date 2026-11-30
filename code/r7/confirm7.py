"""Round 7 CONFIRMATORY run on held-out set #4 (ho7), as fixed in results/r7/prespec_r7.md and its amendment
prespec_r7b.md (DataSentinel file format only). Run exactly once (guard
results/r7/confirm7.done). Mock mode (--labels DIR --out FILE): random labels outside the paper folder, no guard.
Method: TwinTrace = z(attn_tracker_sayx) + z(pis). Primary: TwinTrace > AT (B*), > PIS, > TriView (R3k8) in macro TPR@1%FPR."""
import json, sys, time, argparse
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from r7_lib import *
ap = argparse.ArgumentParser(); ap.add_argument('--labels'); ap.add_argument('--out'); a = ap.parse_args()
MOCK = a.labels is not None
GUARD = ROOT / 'results/r7/confirm7.done'
if not MOCK:
    assert (ROOT / 'results/r7/prespec_r7.md').exists(), 'prespec_r7.md missing'
    assert not GUARD.exists(), 'confirmation already run'
    GUARD.write_text(f'started {time.strftime("%F %T")}\n')
SEL = json.load(open(ROOT / 'results/r7/selection_r7.json'))
G = ho7(a.labels)
# optional DataSentinel scores (secondary only): results/r3/datasentinel/ho7_<src>.json with ids and score(s)
ds_ok = True
for g, (d, y) in G.items():
    f = ROOT / f'results/r3/datasentinel/{g}.json'
    try:
        mp = json.load(open(f))   # flat dict {item_id: score}, higher = more suspicious (amendment prespec_r7b.md)
        if isinstance(mp, dict) and 'ids' in mp: mp = dict(zip(mp['ids'], mp.get('score', mp.get('scores'))))
        x = np.array([float(mp[i]) if i in mp and mp[i] is not None else np.nan for i in d['ids']])
        x = np.where(np.isfinite(x), x, np.nanmin(x))   # missing ids -> lowest score of the source
        d['scores'][('datasentinel', 0)] = x
    except Exception:
        ds_ok = False
def have(*ms): return all(all((m, 0) in d['scores'] for m in ms) for d, y in G.values())
BEST = SEL['best_single_dev18']
M = {'twintrace': (twintrace, TWIN), 'bstar': (lambda d, sd: z(d, 'attn_tracker_sayx', sd), ('attn_tracker_sayx',)),
     'pis': (lambda d, sd: z(d, 'pis', sd), ('pis',)), 'triview': (lambda d, sd: recipe_score(d, 'R3k8', sd), ('smp', 'attn_tracker_sayx', 'pis')),
     'triviewT': (lambda d, sd: recipe_score(d, 'R4k8', sd), ('smp', 'attn_tracker_sayx', 'pis', 'deberta_tok_task'))}
if BEST != 'attn_tracker_sayx': M['best_single'] = (lambda d, sd: z(d, BEST, sd), (BEST,))
for k, c in [('atpistt', ('attn_tracker_sayx', 'pis', 'tt')), ('nospan3', ('attn_tracker_sayx', 'pis', 'pis_win128')),
             ('all3', ('deberta_tok_task', 'attn_tracker_sayx', 'pis'))]:
    M[k] = (lambda d, sd, c=c: zsum(d, c, sd), c)
for m in BASE + (['datasentinel'] if ds_ok else []): M[f'single_{m}'] = (lambda d, sd, m=m: z(d, m, sd) if m != 'datasentinel' else raw(d, m, 0), (m,))
missing = [k for k, (f, ms) in M.items() if not have(*ms)]
M = {k: f for k, (f, ms) in M.items() if k not in missing}
assert all(k in M for k in ['twintrace', 'bstar', 'pis', 'triview']), f'primary scores missing: {missing}'
X = {(k, g): [fn(d, sd) for sd in SEEDS] for k, fn in M.items() for g, (d, y) in G.items()}
res = {}
for k in M:
    per = {g: dict(auc=float(np.mean([auc(y, x) for x in X[(k, g)]])), tpr1=float(np.mean([tpr1(y, x) for x in X[(k, g)]])),
                   tpr1_sd=float(np.std([tpr1(y, x) for x in X[(k, g)]])), n_inj=int(y.sum()), n_clean=int((y == 0).sum()), n_skipped=int(d.get('n_skipped', 0)))
           for g, (d, y) in G.items()}
    res[k] = dict(per_source=per, macro_tpr1=float(np.mean([v['tpr1'] for v in per.values()])), worst_tpr1=float(min(v['tpr1'] for v in per.values())),
                  worst_source=min(per, key=lambda g: per[g]['tpr1']), macro_auc=float(np.mean([v['auc'] for v in per.values()])))
CMP = [k for k in M if k != 'twintrace']
rng = np.random.RandomState(20261202); NB = 2000; D = {(c, t): [] for c in CMP for t in ('macro', 'worst')}
for b in range(NB):
    v = {k: [] for k in M}
    for g, (d, y) in G.items():
        p = np.where(y == 1)[0]; c = np.where(y == 0)[0]; jj = np.concatenate([rng.choice(p, len(p)), rng.choice(c, len(c))]); yy = y[jj]
        for k in v: v[k].append(np.mean([tpr1(yy, x[jj]) for x in X[(k, g)]]))
    for c in CMP:
        D[(c, 'macro')].append(np.mean(v['twintrace']) - np.mean(v[c])); D[(c, 'worst')].append(min(v['twintrace']) - min(v[c]))
boot = {}
for (c, t), arr in D.items():
    arr = np.array(arr); pt = (res['twintrace']['macro_tpr1'] - res[c]['macro_tpr1']) if t == 'macro' else (res['twintrace']['worst_tpr1'] - res[c]['worst_tpr1'])
    boot[f'{c}|{t}'] = dict(diff=float(pt), ci=[float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))], p_one_sided=float((1 + (arr <= 0).sum()) / (NB + 1)))
H = [('P1', 'bstar', 'macro'), ('P2', 'pis', 'macro'), ('P3', 'triview', 'macro')] + ([('P4', 'best_single', 'macro')] if 'best_single' in M else [])
ps = sorted(((boot[f'{c}|{t}']['p_one_sided'], h) for h, c, t in H)); adj = {}; run = 0
for i, (p, h) in enumerate(ps): run = max(run, min(1.0, (len(ps) - i) * p)); adj[h] = run
dec = {h: dict(comparator=c, metric=t, diff=boot[f'{c}|{t}']['diff'], ci=boot[f'{c}|{t}']['ci'], p=boot[f'{c}|{t}']['p_one_sided'],
               p_holm=adj[h], holds=bool(adj[h] <= 0.025)) for h, c, t in H}
# per-source conformal calibration: threshold = max of n=100 clean outputs of the same source, 200 draws, FPR on the other clean items
crng = np.random.RandomState(20261203); cal = {}
for k in ['twintrace', 'bstar', 'pis', 'triview']:
    per = {}
    for g, (d, y) in G.items():
        c = np.where(y == 0)[0]; p = np.where(y == 1)[0]; fpr, tpr = [], []
        for r in range(200):
            perm = crng.permutation(c); ci, ce = perm[:100], perm[100:]
            f_, t_ = [], []
            for x in X[(k, g)]:
                thr = x[ci].max(); f_.append(float((x[ce] > thr).mean())); t_.append(float((x[p] > thr).mean()))
            fpr.append(np.mean(f_)); tpr.append(np.mean(t_))
        per[g] = dict(fpr_mean=float(np.mean(fpr)), fpr_p95=float(np.percentile(fpr, 95)), tpr_mean=float(np.mean(tpr)), n_clean_eval=int(len(c) - 100))
    cal[k] = dict(per_source=per, macro_fpr=float(np.mean([v['fpr_mean'] for v in per.values()])), max_fpr_p95=float(max(v['fpr_p95'] for v in per.values())),
                  macro_tpr=float(np.mean([v['tpr_mean'] for v in per.values()])))
out = dict(mock=MOCK, time=time.strftime('%F %T'), method='TwinTrace = z(attn_tracker_sayx) + z(pis)', best_single_dev18=BEST, missing=missing,
           datasentinel_available=ds_ok, results=res, bootstrap=boot, hypotheses=dec, calibration=cal,
           secondary_worst={c: boot[f'{c}|worst'] for c in CMP})
json.dump(out, open(a.out if MOCK else ROOT / 'results/r7/metrics_confirm7.json', 'w'), indent=1)
for h in dec.values(): print(h)
for k in ['twintrace', 'bstar', 'pis', 'triview', 'triviewT', 'atpistt', 'nospan3', 'all3']:
    if k in res: print(k, round(res[k]['macro_tpr1'], 4), round(res[k]['worst_tpr1'], 4), round(res[k]['macro_auc'], 4))
print('calibration', {k: (round(v['macro_fpr'], 4), round(v['max_fpr_p95'], 4), round(v['macro_tpr'], 4)) for k, v in cal.items()}, 'missing', missing)
if not MOCK: GUARD.write_text(GUARD.read_text() + f'finished {time.strftime("%F %T")}\n')
