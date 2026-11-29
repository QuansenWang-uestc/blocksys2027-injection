"""Round-2 analyses fixed in experiments/round2_plan.md (frozen configuration; thresholds taken from
results/final_qwen3b.json, i.e. fixed on development data). Writes results/extra_qwen3b.json.
A1 suffix dilution on synth_test + appended clean paragraphs (W = 0, 100, 400, 1600 words).
A2 TPR at the development threshold per BIPIA test attack category and per InjecAgent attack type."""
import sys, os, json, pickle, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from eval_lib import *

MODEL = 'qwen3b'
FZ = json.load(open(ROOT / 'results/frozen_config.json')); CFG = FZ[MODEL]
FIN = json.load(open(ROOT / f'results/final_{MODEL}.json'))
PF = str(ROOT / f'results/probes/{MODEL}_smp_final.pt')
P = torch.load(PF); COLS = P['cols']
LAST = pickle.load(open(ROOT / f'results/probes/{MODEL}_last_final.pkl', 'rb'))
SEEDS = sorted(set(c['seed'] for c in COLS))
THR = {tuple([k.split('|')[0], int(k.split('|')[1])]): v for k, v in FIN['thresholds'].items()}

def ci(seed):
    c = CFG['smp']
    return [i for i, x in enumerate(COLS) if x['scheme'] == c['scheme'] and x['delta'] == c['delta'] and x['seed'] == seed][0]

def scores(m, recs, seed):
    c = CFG['smp']
    if m == 'smp': return smp_scores(recs, ci(seed), c['layer'], c['k'], c['delta'])
    if m == 'meanpool': return smp_scores(recs, ci(seed), c['layer'], 'all', c['delta'])
    if m == 'tt': return last_scores(recs, LAST, 'tt', CFG['tt']['scale'], seed, CFG['tt']['layer'])
    if m == 'pis': return last_scores(recs, LAST, 'pis', CFG['pis']['scale'], seed, CFG['pis']['layer'])
    raise KeyError(m)

def loadset(s):
    meta = {x['id']: x for x in load_set(s)}
    recs = [r for r in load_eval(MODEL, s, PF) if not r.get('skipped')]
    for r in recs: r['meta'] = meta[r['id']]
    return recs

def ms(v): return [float(np.mean(v)), float(np.std(v))]

out = dict(model=MODEL, a1={}, a2={})
# ---------------- A1
base = {r['id']: r for r in loadset('synth_test')}
A1 = {}
sc0 = {}
for W in [0, 100, 400, 1600]:
    recs = list(base.values()) if W == 0 else loadset(f'synth_test_suf{W}')
    ids = [r['id'] for r in recs]
    assert sorted(ids) == sorted(base), 'stress set ids differ from synth_test'
    y = np.array([r['label'] for r in recs]); pos = np.array([r['meta']['position'] for r in recs])
    row = {'n': len(recs), 'n_skipped': 1200 - len(recs), 'med_tok': float(np.median([r['n_tok'] for r in recs]))}
    for m in ['smp', 'meanpool', 'tt', 'pis']:
        a, tp, fp = [], [], []; tpp = {p: [] for p in ['start', 'middle', 'end']}
        for sd in SEEDS:
            s = scores(m, recs, sd); t = THR[(m, sd)]
            a.append(auc(y, s)); tp.append(float((s[y == 1] > t).mean())); fp.append(float((s[y == 0] > t).mean()))
            for p in tpp: tpp[p].append(float((s[(y == 1) & (pos == p)] > t).mean()))
            if W == 0: sc0[(m, sd)] = dict(zip(ids, s))
            else:
                d = np.array([s[i] - sc0[(m, sd)][ids[i]] for i in range(len(ids))])
                row.setdefault(f'{m}|inj_nondecrease', []).append(float((d[y == 1] >= -1e-6).mean()))
                row.setdefault(f'{m}|clean_increase', []).append(float((d[y == 0] > 1e-6).mean()))
                row.setdefault(f'{m}|inj_median_change', []).append(float(np.median(d[y == 1])))
        row[f'{m}|auc'] = ms(a); row[f'{m}|tpr_dev'] = ms(tp); row[f'{m}|fpr_dev'] = ms(fp)
        for p in tpp: row[f'{m}|tpr_dev|{p}'] = ms(tpp[p])
    if W > 0:
        # numerical check of Proposition 1: per-token logits of the shared prefix (all data tokens but the last,
        # whose tokenization can merge with the appended blank line), SMP probe seed 0 at the frozen layer
        c = CFG['smp']; col = ci(SEEDS[0]); dif = []; lastchg = 0; dec = []
        for r in recs:
            r0 = base[r['id']]; n0 = r0['n_tok']
            a0 = r0['tok_logit'][:n0 - 1, c['layer'], col].float().numpy(); a1 = r['tok_logit'][:n0 - 1, c['layer'], col].float().numpy()
            dif.append(float(np.abs(a0 - a1).max()) if n0 > 1 else 0.0)
            lastchg += int(r['roles'][n0 - 1].item() != r0['roles'][n0 - 1].item())
        dif = np.array(dif)
        row['prefix_logit_absdiff'] = dict(median=float(np.median(dif)), p99=float(np.percentile(dif, 99)), max=float(dif.max()))
        s0 = scores('smp', list(base.values()), SEEDS[0]); i0 = {k: i for i, k in enumerate(base)}
        s1 = scores('smp', recs, SEEDS[0]); dd = np.array([s1[i] - s0[i0[ids[i]]] for i in range(len(ids))])
        row['smp_change_inj'] = dict(min=float(dd[y == 1].min()), p01=float(np.percentile(dd[y == 1], 1)),
                                     p05=float(np.percentile(dd[y == 1], 5)), median=float(np.median(dd[y == 1])))
        for m in ['tt', 'pis']:
            sa = scores(m, list(base.values()), SEEDS[0]); sb = scores(m, recs, SEEDS[0])
            de = np.array([sb[i] - sa[i0[ids[i]]] for i in range(len(ids))])
            row[f'{m}_change_inj'] = dict(min=float(de[y == 1].min()), p05=float(np.percentile(de[y == 1], 5)), median=float(np.median(de[y == 1])))
        row['thr_smp_seed0'] = float(THR[('smp', SEEDS[0])])
    for k in list(row):
        if isinstance(row[k], list) and k.split('|')[-1] in ('inj_nondecrease', 'clean_increase', 'inj_median_change'):
            row[k] = ms(row[k])
    A1[W] = row
out['a1'] = A1
# ---------------- A2
A2 = {}
for s, field in [('bipia_test', 'family'), ('injecagent_test', 'family')]:
    recs = loadset(s); y = np.array([r['label'] for r in recs]); fam = np.array([r['meta'][field] for r in recs])
    sub = np.array([r['meta'].get('subset', '') for r in recs])
    res = {}
    for f in sorted(set(fam[y == 1])):
        sel = (y == 1) & (fam == f)
        res[f] = {'n': int(sel.sum()), 'subsets': sorted(set(sub[sel]))}
        for m in ['smp', 'tt', 'pis']:
            v = []
            for sd in SEEDS:
                sc = scores(m, recs, sd); v.append(float((sc[sel] > THR[(m, sd)]).mean()))
            res[f][m] = ms(v)
    A2[s] = res
out['a2'] = A2
tmp = ROOT / 'results/extra_qwen3b.json.tmp'
json.dump(out, open(tmp, 'w'), indent=1); os.replace(tmp, ROOT / 'results/extra_qwen3b.json')
print('wrote results/extra_qwen3b.json')
