"""Development-pool strata (reviewer request: per-template / per-suite results, trigger-bearing vs trigger-free).
TPR of the injected items of a stratum at the method's 1%-FPR threshold from the clean items of the item's group
(AgentDojo: all AgentDojo clean outputs), averaged over seeds; per-suite AgentDojo ROC-AUC uses the suite's clean outputs.
Trigger-bearing = the injected span matches the TRIG regex of strata_r3.py (same definition as the held-out strata).
Output results/r3/strata_dev.json"""
import json, pickle, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strata_r3 import TRIG, thr_at, ROOT, A
from scipy.stats import rankdata

def fast_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def load(s):
    d = pickle.load(open(A / f'{s}.pkl', 'rb'))
    items = {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/built/{s}.jsonl')}
    return d, [items[i] for i in d['ids']]

def main():
    out = {}
    # AgentDojo: suite and template
    d, it = load('agentdojo'); y = np.array([x['label'] for x in it])
    suite = np.array([x['suite'] for x in it]); fam = np.array([x['family'] for x in it])
    # AgentDojo items carry no span offsets; every template except 'direct' ("TODO: {goal}") contains an override cue
    trig = np.array([x['label'] == 1 and x['family'] != 'direct' for x in it])
    res = {}
    for (m, sd), x in d['scores'].items():
        x = np.where(np.isfinite(np.asarray(x, float)), np.asarray(x, float), -1e9); t = thr_at(x[y == 0]); r = res.setdefault(m, {})
        for f in sorted(set(fam) - {'clean'}):
            r.setdefault(f'template={f}', []).append(float((x[(fam == f)] > t).mean()))
        for su in sorted(set(suite)):
            msk = suite == su
            r.setdefault(f'suite={su}|tpr1', []).append(float((x[msk & (y == 1)] > t).mean()))
            r.setdefault(f'suite={su}|auc', []).append(float(fast_auc(y[msk], x[msk])))
        for tg in [True, False]:
            r.setdefault(f'trigger={"yes" if tg else "no"}', []).append(float((x[(y == 1) & (trig == tg)] > t).mean()) if ((y == 1) & (trig == tg)).any() else np.nan)
    out['agentdojo'] = dict(n={**{f'template={f}': int((fam == f).sum()) for f in set(fam) - {'clean'}},
                               **{f'suite={s}': [int(((suite == s) & (y == 0)).sum()), int(((suite == s) & (y == 1)).sum())] for s in set(suite)},
                               'trigger=yes': int(((y == 1) & trig).sum()), 'trigger=no': int(((y == 1) & ~trig).sum())},
                            val={m: {k: float(np.nanmean(v)) for k, v in r.items()} for m, r in res.items()})
    # trigger strata in the other development groups (group-own threshold)
    for s, gkey in [('synth_test', None), ('bipia_test', 'subset'), ('injecagent_test', None)]:
        d, it = load(s); y = np.array([x['label'] for x in it])
        if s == 'injecagent_test':
            dc, itc = load('injecagent_clean'); y = np.concatenate([y, [0] * len(itc)]); it = it + itc
            d = dict(scores={k: np.concatenate([np.asarray(d['scores'][k]), np.asarray(dc['scores'][k])]) for k in set(d['scores']) & set(dc['scores'])})
        grp = np.array([x.get(gkey, '') if gkey else '' for x in it])
        trig = np.array([bool(TRIG.search(''.join(x['data'][a:b] for a, b in x['inj_spans']))) if x['label'] else False for x in it])
        res = {}
        for (m, sd), x in d['scores'].items():
            x = np.where(np.isfinite(np.asarray(x, float)), np.asarray(x, float), -1e9); r = res.setdefault(m, {})
            hit = np.zeros(len(x), bool)
            for g in set(grp):
                msk = grp == g; t = thr_at(x[msk & (y == 0)]); hit[msk] = x[msk] > t
            for tg in [True, False]:
                sel = (y == 1) & (trig == tg)
                r.setdefault(f'trigger={"yes" if tg else "no"}', []).append(float(hit[sel].mean()) if sel.any() else np.nan)
        out[s] = dict(n={'trigger=yes': int(((y == 1) & trig).sum()), 'trigger=no': int(((y == 1) & ~trig).sum())},
                      val={m: {k: float(np.nanmean(v)) for k, v in r.items()} for m, r in res.items()})
    json.dump(out, open(ROOT / 'results/r3/strata_dev.json', 'w'), indent=1)
    for s in out:
        print(s, out[s]['n'])
        for m in ['spanfocus', 'smp', 'attn_tracker_sayx', 'tt', 'piguard']:
            if m in out[s]['val']: print('  ', m, {k: round(v, 3) for k, v in out[s]['val'][m].items()})

if __name__ == '__main__':
    main()
