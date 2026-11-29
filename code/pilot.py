"""Pilot / design selection on DEV ONLY (synth_val + BIPIA train split). Never touches test sets."""
import sys, os, json, pickle, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from eval_lib import *

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'qwen3b'
TAG = sys.argv[2] if len(sys.argv) > 2 else 'explore'
PF = str(ROOT / f'results/probes/{MODEL}_smp_{TAG}.pt')
DEV = ['synth_val', 'bipia_dev']
KS = [1, 2, 4, 8, 16, 32, 'all']

def main():
    P = torch.load(PF); cols = P['cols']; nL = P['W'].shape[0]
    last = pickle.load(open(ROOT / f'results/probes/{MODEL}_last_{TAG}.pkl', 'rb'))
    G = []  # list of (group name, y, recs subset)
    for s in DEV:
        items = load_set(s); recs = load_eval(MODEL, s, PF)
        ok = [r for r in recs if not r.get('skipped')]
        print(s, 'records', len(recs), 'skipped', len(recs) - len(ok))
        gb = groups(items, ok)
        for g, idx in gb.items():
            G.append((f'{s}:{g}', np.array([ok[i]['label'] for i in idx]), [ok[i] for i in idx]))
    res = {}
    def macro(fn):
        return [auc(y, fn(rs)) for _, y, rs in G]
    for c, col in enumerate(cols):
        for li in range(nL):
            for k in KS:
                a = macro(lambda rs: smp_scores(rs, c, li, k, col['delta']))
                res[f"smp|{col['scheme']}|d{int(col['delta'])}|L{li}|k{k}"] = a
    seeds = sorted(set(k[2] for k in last))
    for kind in ['tt', 'pis']:
        for scale in ['raw', 'std']:
            for li in range(nL):
                res[f'{kind}|{scale}|L{li}'] = macro(lambda rs: last_scores(rs, last, kind, scale, seeds[0], li))
    res['ppl|mean'] = macro(lambda rs: ppl_scores(rs)); res['ppl|w16'] = macro(lambda rs: ppl_scores(rs, 16))
    res['kad'] = macro(kad_scores)
    names = [g for g, _, _ in G]
    rows = sorted(((np.mean(v), k) for k, v in res.items()), reverse=True)
    best = {}
    for fam in ['smp', 'tt', 'pis', 'ppl', 'kad']:
        best[fam] = max((r for r in rows if r[1].startswith(fam)), key=lambda r: r[0])
    out = dict(groups=names, auc=res, best={k: dict(key=v[1], macro=v[0], per_group=res[v[1]]) for k, v in best.items()})
    # paired bootstrap of macro-AUC difference (best SMP - best TT), stratified within each group
    def score_fn(key):
        p = key.split('|')
        if p[0] == 'smp':
            c = [i for i, col in enumerate(cols) if col['scheme'] == p[1] and int(col['delta']) == int(p[2][1:])][0]
            k = p[4][1:]; k = 'all' if k == 'all' else int(k)
            return lambda rs: smp_scores(rs, c, int(p[3][1:]), k, cols[c]['delta'])
        return lambda rs: last_scores(rs, last, p[0], p[1], seeds[0], int(p[2][1:]))
    fa, fb = score_fn(best['smp'][1]), score_fn(best['tt'][1])
    SA = [fa(rs) for _, _, rs in G]; SB = [fb(rs) for _, _, rs in G]
    rng = np.random.RandomState(0); diffs = []
    for b in range(1000):
        da = []; db = []
        for (g, y, rs), sa, sb in zip(G, SA, SB):
            pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
            ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            da.append(auc(y[ix], sa[ix])); db.append(auc(y[ix], sb[ix]))
        diffs.append(np.mean(da) - np.mean(db))
    out['boot_smp_minus_tt'] = dict(mean=float(np.mean(diffs)), lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)))
    json.dump(out, open(ROOT / f'results/pilot_{MODEL}_{TAG}.json', 'w'), indent=1)
    print('groups', names)
    for k, v in out['best'].items():
        print(k, v['key'], round(v['macro'], 4), [round(x, 4) for x in v['per_group']])
    print('boot SMP-TT', out['boot_smp_minus_tt'])
    print('top 15 configs:')
    for m, k in rows[:15]:
        print(round(m, 4), k, [round(x, 3) for x in res[k]])

if __name__ == '__main__':
    main()
