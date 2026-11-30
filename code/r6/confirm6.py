"""Round 6b CONFIRMATORY run on held-out set #3 (ho6), as fixed in results/r6/prespec_r6.md AND its amendment
results/r6/prespec_r6b.md (primary family P1-P6 on macro TPR@1%FPR; everything else unchanged). The r6 version of this file (hash listed in prespec_r6.md) was updated for r6b before any ho6 label was read.
Original docstring: Round 6 CONFIRMATORY run on held-out set #3 (ho6), as fixed in results/r6/prespec_r6.md. Run exactly once (guard
results/r6/confirm6.done). Mock mode (--labels DIR --out FILE): random labels outside the paper folder, no guard.
Frozen inputs: results/r6/selection_r6.json (recipe and comparators chosen on the 14 development groups)."""
import json, sys, time, argparse, itertools
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from r6_lib import *
ap = argparse.ArgumentParser(); ap.add_argument('--labels'); ap.add_argument('--out'); a = ap.parse_args()
MOCK = a.labels is not None
GUARD = ROOT / 'results/r6/confirm6.done'
if not MOCK:
    assert (ROOT / 'results/r6/prespec_r6.md').exists() and (ROOT / 'results/r6/prespec_r6b.md').exists(), 'prespec missing'
    assert not GUARD.exists(), 'confirmation already run'
    GUARD.write_text(f'started {time.strftime("%F %T")}\n')
SEL = json.load(open(ROOT / 'results/r6/selection_r6.json')); SB = json.load(open(ROOT / 'results/r6/selection_r6b.json'))
G = ho6(a.labels)
REC = SEL['recipe']
M = {'recipe': lambda d, sd: recipe_score(d, REC, sd), 'bstar': lambda d, sd: z(d, SEL['bstar'], sd)}
for k, c in [('ots2', SEL['ots2']), ('ots3', SEL['ots3']), ('all3', SEL['all3_best']), ('atpis', 'attn_tracker_sayx+pis'),
             ('atpistt', 'attn_tracker_sayx+pis+tt'), ('nospan2', SB['nospan2']), ('nospan3', SB['nospan3'])]:
    M[k] = lambda d, sd, c=tuple(c.split('+')): zsum(d, c, sd)
for n in RECIPES:
    if n != REC: M[f'recipe_{n}'] = lambda d, sd, n=n: recipe_score(d, n, sd)
for m in BASE: M[f'single_{m}'] = lambda d, sd, m=m: z(d, m, sd)
X = {(k, g): [fn(d, sd) for sd in SEEDS] for k, fn in M.items() for g, (d, y) in G.items()}
res = {}
for k in M:
    per = {g: dict(auc=float(np.mean([auc(y, x) for x in X[(k, g)]])), tpr1=float(np.mean([tpr1(y, x) for x in X[(k, g)]])),
                   tpr1_sd=float(np.std([tpr1(y, x) for x in X[(k, g)]])), n_inj=int(y.sum()), n_clean=int((y == 0).sum()), n_skipped=int(d.get('n_skipped', 0)))
           for g, (d, y) in G.items()}
    res[k] = dict(per_source=per, macro_tpr1=float(np.mean([v['tpr1'] for v in per.values()])), worst_tpr1=float(min(v['tpr1'] for v in per.values())),
                  worst_source=min(per, key=lambda g: per[g]['tpr1']), macro_auc=float(np.mean([v['auc'] for v in per.values()])))
# paired stratified bootstrap
CMP = ['bstar', 'ots2', 'ots3', 'all3', 'atpis', 'atpistt', 'nospan2', 'nospan3'] + [k for k in M if k.startswith('single_') or k.startswith('recipe_')]
rng = np.random.RandomState(20261201); NB = 2000; D = {(c, t): [] for c in CMP for t in ('macro', 'worst')}
for b in range(NB):
    v = {k: [] for k in ['recipe'] + CMP}
    for g, (d, y) in G.items():
        p = np.where(y == 1)[0]; c = np.where(y == 0)[0]; jj = np.concatenate([rng.choice(p, len(p)), rng.choice(c, len(c))]); yy = y[jj]
        for k in v: v[k].append(np.mean([tpr1(yy, x[jj]) for x in X[(k, g)]]))
    for c in CMP:
        D[(c, 'macro')].append(np.mean(v['recipe']) - np.mean(v[c])); D[(c, 'worst')].append(min(v['recipe']) - min(v[c]))
boot = {}
for (c, t), arr in D.items():
    arr = np.array(arr); pt = (res['recipe']['macro_tpr1'] - res[c]['macro_tpr1']) if t == 'macro' else (res['recipe']['worst_tpr1'] - res[c]['worst_tpr1'])
    boot[f'{c}|{t}'] = dict(diff=float(pt), ci=[float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))], p_one_sided=float((1 + (arr <= 0).sum()) / (NB + 1)))
H = [('P1', 'atpis', 'macro'), ('P2', 'atpistt', 'macro'), ('P3', 'nospan3', 'macro'), ('P4', 'bstar', 'macro'), ('P5', 'ots2', 'macro'), ('P6', 'ots3', 'macro')]
assert SB['nospan2'] == 'attn_tracker_sayx+pis' and SB['best_single'] == SEL['bstar']   # as stated in prespec_r6b.md
ps = sorted(((boot[f'{c}|{t}']['p_one_sided'], h) for h, c, t in H)); adj = {}; run = 0
for i, (p, h) in enumerate(ps): run = max(run, min(1.0, (len(ps) - i) * p)); adj[h] = run
dec = {h: dict(comparator=c, metric=t, diff=boot[f'{c}|{t}']['diff'], ci=boot[f'{c}|{t}']['ci'], p=boot[f'{c}|{t}']['p_one_sided'],
               p_holm=adj[h], holds=bool(adj[h] <= 0.025)) for h, c, t in H}
out = dict(mock=MOCK, time=time.strftime('%F %T'), recipe=REC, method_name='TriView+T', comparators=dict({k: SEL[k] for k in ['bstar', 'ots2', 'ots3', 'all3_best']}, nospan2=SB['nospan2'], nospan3=SB['nospan3'], atpis='attn_tracker_sayx+pis', atpistt='attn_tracker_sayx+pis+tt'),
           results=res, bootstrap=boot, hypotheses=dec, secondary_all3={t: boot[f'all3|{t}'] for t in ('macro', 'worst')},
           secondary_worst={c: boot[f'{c}|worst'] for c in CMP})
json.dump(out, open(a.out if MOCK else ROOT / 'results/r6/metrics_confirm6.json', 'w'), indent=1)
for h in dec.values(): print(h)
print('recipe', REC, res['recipe']['macro_tpr1'], res['recipe']['worst_tpr1'])
for k in ['bstar', 'ots2', 'ots3', 'all3', 'atpis', 'atpistt', 'nospan3']: print(k, res[k]['macro_tpr1'], res[k]['worst_tpr1'])
if not MOCK: GUARD.write_text(GUARD.read_text() + f'finished {time.strftime("%F %T")}\n')
