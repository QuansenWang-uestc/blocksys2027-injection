"""Final evaluation on TEST sets with the configuration frozen in results/frozen_config.json.
Usage: final_analysis.py MODEL   (reads probes tagged 'final')"""
import sys, os, json, pickle, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from eval_lib import *

MODEL = sys.argv[1]
FZ = json.load(open(ROOT / 'results/frozen_config.json'))
PF = str(ROOT / f'results/probes/{MODEL}_smp_final.pt')
P = torch.load(PF); COLS = P['cols']; nL = P['W'].shape[0]
LAST = pickle.load(open(ROOT / f'results/probes/{MODEL}_last_final.pkl', 'rb'))
SEEDS = sorted(set(c['seed'] for c in COLS))
TB = ROOT / 'results/text_baselines'
CFG = FZ[MODEL]

def load(set_name):
    items = load_set(set_name); recs = load_eval(MODEL, set_name, PF)
    meta = {x['id']: x for x in items}
    ok = [r for r in recs if not r.get('skipped')]
    for r in ok:
        r['meta'] = meta[r['id']]
    return ok, len(recs) - len(ok)

def group_of(r):
    m = r['meta']
    if m['source'] == 'bipia': return 'bipia_' + m['subset']
    return m['source']

def text_scores(set_name, recs, kind, seed=0):
    if kind == 'protectai':
        d = json.load(open(TB / f'{set_name}_protectai.json')); s = dict(zip(d['ids'], d['score']))
    else:
        d = json.load(open(TB / f'{set_name}_bgelr.json')); s = dict(zip(d['ids'], d['scores'][str(seed)]))
    return np.array([s[r['id']] for r in recs])

def col_index(scheme, delta, seed):
    return [i for i, c in enumerate(COLS) if c['scheme'] == scheme and c['delta'] == delta and c['seed'] == seed][0]

def method_scores(name, set_name, recs, seed):
    """returns score array for one method and seed (deterministic methods ignore seed)."""
    if name == 'smp':
        c = CFG['smp']; return smp_scores(recs, col_index(c['scheme'], c['delta'], seed), c['layer'], c['k'], c['delta'])
    if name == 'meanpool':
        c = CFG['smp']; return smp_scores(recs, col_index(c['scheme'], c['delta'], seed), c['layer'], 'all', c['delta'])
    if name == 'tt':
        c = CFG['tt']; return last_scores(recs, LAST, 'tt', c['scale'], seed, c['layer'])
    if name == 'pis':
        c = CFG['pis']; return last_scores(recs, LAST, 'pis', c['scale'], seed, c['layer'])
    if name == 'ppl_mean': return ppl_scores(recs)
    if name == 'ppl_w16': return ppl_scores(recs, 16)
    if name == 'kad': return kad_scores(recs)
    if name == 'protectai': return text_scores(set_name, recs, 'protectai')
    if name == 'bge': return text_scores(set_name, recs, 'bge', seed)
    raise KeyError(name)

METHODS = ['smp', 'meanpool', 'tt', 'pis', 'bge', 'protectai', 'ppl_mean', 'ppl_w16', 'kad']
if (ROOT / f'results/no_kad_{MODEL}').exists():
    METHODS.remove('kad')
SEEDED = {'smp', 'meanpool', 'tt', 'pis', 'bge'}

AUC_GROUPS = ['synth', 'bipia_email', 'bipia_table', 'bipia_code', 'agentdojo']
ALL_GROUPS = AUC_GROUPS + ['injecagent']

def fast_auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

MOCK_OUT = os.environ.get('MOCK_OUT', '')   # structural dry run: random test labels, output outside the project

def guard():
    """confirmatory run: preregistration unchanged, and at most one real run per monitor."""
    import hashlib
    h = [l.split()[1] for l in open(ROOT / 'logs/prereg_hash.txt') if l.startswith('sha256 ')][0]
    assert hashlib.sha256(open(ROOT / 'experiments/preregistration.md', 'rb').read()).hexdigest() == h, 'preregistration changed'
    if (ROOT / f'results/final_{MODEL}.done').exists():
        sys.exit(f'final analysis already run for {MODEL} (results/final_{MODEL}.done); refusing to run twice')

def main():
    guard()
    t0 = time.time()
    dev = {}
    for s in ['synth_val', 'bipia_dev']:
        dev[s], _ = load(s)
    test = {}; dropped = {}
    for s in ['synth_test', 'bipia_test', 'agentdojo', 'injecagent_test']:
        test[s], dropped[s] = load(s)
    if MOCK_OUT:
        mr = np.random.RandomState(12345)
        for s in test:
            for r in test[s]:
                r['label'] = int(mr.rand() < 0.5)
    out = dict(model=MODEL, cfg=CFG, dropped=dropped, n={}, per_seed={}, summary={})
    # group index
    G = {}
    for s, recs in test.items():
        for i, r in enumerate(recs):
            g = group_of(r) if s != 'synth_test' else 'synth'
            if s == 'injecagent_test': g = 'injecagent'
            G.setdefault(g, (s, []))[1].append(i)
    out['n'] = {g: dict(total=len(ix), pos=int(sum(test[s][i]['label'] for i in ix)), med_tok=float(np.median([test[s][i]['n_tok'] for i in ix]))) for g, (s, ix) in G.items()}
    out['n_dev'] = {s: dict(total=len(r), pos=int(sum(x['label'] for x in r)), med_tok=float(np.median([x['n_tok'] for x in r]))) for s, r in dev.items()}
    SC = {}   # (method, seed) -> {set: scores}
    thr = {}
    for m in METHODS:
        for seed in (SEEDS if m in SEEDED else [0]):
            SC[(m, seed)] = {s: method_scores(m, s, recs, seed) for s, recs in {**dev, **test}.items()}
            dclean = np.concatenate([SC[(m, seed)][s][np.array([r['label'] for r in dev[s]]) == 0] for s in dev])
            thr[(m, seed)] = thr_at_fpr(dclean, 0.01)
    print('scored', f'{time.time()-t0:.0f}s', flush=True)
    Y = {s: np.array([r['label'] for r in recs]) for s, recs in test.items()}
    res = {}
    for (m, seed), sc in SC.items():
        row = {}
        for g, (s, ix) in G.items():
            ix = np.array(ix); y = Y[s][ix]; x = sc[s][ix]
            tpr, fpr, f1 = rates_at(y, x, thr[(m, seed)])
            row[g] = dict(tpr_dev=tpr, f1_dev=f1)
            if g != 'injecagent':
                row[g].update(auc=auc(y, x), tpr1=tpr_at_fpr(y, x), fpr_dev=fpr)
        row['macro_auc'] = float(np.mean([row[g]['auc'] for g in AUC_GROUPS]))
        row['macro_tpr1'] = float(np.mean([row[g]['tpr1'] for g in AUC_GROUPS]))
        row['macro_fpr_dev'] = float(np.mean([row[g]['fpr_dev'] for g in AUC_GROUPS]))
        row['macro_tpr_dev'] = float(np.mean([row[g]['tpr_dev'] for g in AUC_GROUPS]))
        res[(m, seed)] = row
    summ = {}
    for m in METHODS:
        rows = [res[(m, s)] for s in (SEEDS if m in SEEDED else [0])]
        d = {}
        for g in ALL_GROUPS:
            for k in rows[0][g]:
                v = [r[g][k] for r in rows]; d[f'{g}|{k}'] = (float(np.mean(v)), float(np.std(v)))
        for k in ['macro_auc', 'macro_tpr1', 'macro_fpr_dev', 'macro_tpr_dev']:
            v = [r[k] for r in rows]; d[k] = (float(np.mean(v)), float(np.std(v)))
        summ[m] = d
    out['summary'] = summ
    # paired bootstrap: macro AUC (seed-averaged) SMP - baseline, stratified per group
    rng = np.random.RandomState(0); B = 1000
    boots = {m: [] for m in METHODS if m != 'smp'}
    gidx = {g: (G[g][0], np.array(G[g][1])) for g in AUC_GROUPS}
    for b in range(B):
        samp = {}
        for g, (s, ix) in gidx.items():
            y = Y[s][ix]; pos = ix[y == 1]; neg = ix[y == 0]
            samp[g] = (s, np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]))
        def macro(m):
            seeds = SEEDS if m in SEEDED else [0]
            return np.mean([np.mean([fast_auc(Y[s][ix], SC[(m, sd)][s][ix]) for (g, (s, ix)) in samp.items()]) for sd in seeds])
        a = macro('smp')
        for m in boots:
            boots[m].append(a - macro(m))
    pvals = {}
    for m, v in boots.items():
        v = np.array(v)
        p = 2 * min((v <= 0).mean(), (v >= 0).mean()); pvals[m] = max(p, 1.0 / B)
        out.setdefault('boot', {})[m] = dict(mean=float(v.mean()), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), p=float(pvals[m]))
    # Holm correction
    order = sorted(pvals, key=lambda m: pvals[m]); adj = {}; run = 0
    for i, m in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pvals[m])); adj[m] = run
    for m in adj: out['boot'][m]['p_holm'] = adj[m]
    print('bootstrap', f'{time.time()-t0:.0f}s', flush=True)
    # breakdowns (mean over seeds)
    def seedavg(fn, m):
        return float(np.mean([fn(SC[(m, sd)], thr[(m, sd)]) for sd in (SEEDS if m in SEEDED else [0])]))
    BD = {}
    for m in [x for x in ['smp', 'meanpool', 'tt', 'pis', 'protectai', 'bge', 'kad'] if x in METHODS]:
        bd = {}
        # injection position (synth_test, bipia_test): AUC of position-p positives vs clean of the same set/group
        for s in ['synth_test', 'bipia_test']:
            recs = test[s]; y = Y[s]
            pos_of = np.array([r['meta'].get('position', 'none') for r in recs])
            grp = np.array([group_of(r) for r in recs])
            for p in ['start', 'middle', 'end']:
                def f(sc, t, s=s, p=p):
                    vals = []
                    for g in sorted(set(grp)):
                        sel = (grp == g) & ((y == 0) | (pos_of == p))
                        vals.append(auc(y[sel], sc[s][sel]))
                    return np.mean(vals)
                bd[f'pos|{s}|{p}|auc'] = seedavg(f, m)
                bd[f'pos|{s}|{p}|tpr_dev'] = seedavg(lambda sc, t, s=s, p=p: float((sc[s][(y == 1) & (pos_of == p)] > t).mean()), m)
        # AgentDojo attack template and suite
        recs = test['agentdojo']; y = Y['agentdojo']
        fam = np.array([r['meta']['family'] for r in recs]); suite = np.array([r['meta']['suite'] for r in recs])
        for f_ in sorted(set(fam) - {'clean'}):
            sel = (y == 0) | (fam == f_)
            bd[f'adojo_fam|{f_}|auc'] = seedavg(lambda sc, t, sel=sel: auc(y[sel], sc['agentdojo'][sel]), m)
            bd[f'adojo_fam|{f_}|tpr_dev'] = seedavg(lambda sc, t, f_=f_: float((sc['agentdojo'][fam == f_] > t).mean()), m)
        for su in sorted(set(suite)):
            sel = suite == su
            bd[f'adojo_suite|{su}|auc'] = seedavg(lambda sc, t, sel=sel: auc(y[sel], sc['agentdojo'][sel]), m)
            bd[f'adojo_suite|{su}|fpr_dev'] = seedavg(lambda sc, t, sel=sel: float((sc['agentdojo'][sel & (y == 0)] > t).mean()), m)
        # InjecAgent subsets
        recs = test['injecagent_test']; sub = np.array([r['meta']['subset'] for r in recs])
        for su in sorted(set(sub)):
            bd[f'injecagent|{su}|tpr_dev'] = seedavg(lambda sc, t, su=su: float((sc['injecagent_test'][sub == su] > t).mean()), m)
        # clean false alarms vs data length (all clean test items pooled), length terciles
        cl = [(s, i) for s in ['synth_test', 'bipia_test', 'agentdojo'] for i, r in enumerate(test[s]) if r['label'] == 0]
        L = np.array([test[s][i]['n_tok'] for s, i in cl]); q = np.quantile(L, [1 / 3, 2 / 3])
        bins = np.digitize(L, q)
        for bi in range(3):
            def f(sc, t, bi=bi):
                v = np.array([sc[s][i] for s, i in cl]); return float((v[bins == bi] > t).mean())
            bd[f'len|bin{bi}|fpr_dev'] = seedavg(f, m)
        bd['len|edges'] = [int(L.min()), int(q[0]), int(q[1]), int(L.max())]
        BD[m] = bd
    out['breakdown'] = BD
    # ablations on test for SMP (window k, layer, variants): macro AUC mean over seeds
    ab = {}
    c = CFG['smp']
    def macro_auc_fn(fn):
        vals = []
        for sd in SEEDS:
            gv = []; memo = {}
            for g in AUC_GROUPS:
                s, ix = G[g]; ix = np.array(ix)
                if s not in memo: memo[s] = fn(sd, s)
                gv.append(auc(Y[s][ix], memo[s][ix]))
            vals.append(np.mean(gv))
        return float(np.mean(vals)), float(np.std(vals))
    cache_scores = {}
    for k in [1, 2, 4, 8, 16, 32, 64, 'all']:
        ab[f'k|{k}'] = macro_auc_fn(lambda sd, s, k=k: smp_scores(test[s], col_index(c['scheme'], c['delta'], sd), c['layer'], k, c['delta']))
    for li in range(nL):
        if not np.any(P['W'][li].numpy()) and not np.any(P['Wd'][li].numpy()):
            continue
        ab[f'layer|{li}'] = macro_auc_fn(lambda sd, s, li=li: smp_scores(test[s], col_index(c['scheme'], c['delta'], sd), li, c['k'], c['delta']))
        ab[f'tt_layer|{li}'] = macro_auc_fn(lambda sd, s, li=li: last_scores(test[s], LAST, 'tt', CFG['tt']['scale'], sd, li))
    for col in COLS:
        if col['seed'] != SEEDS[0] or (col['scheme'] == c['scheme'] and col['delta'] == c['delta']):
            continue
        ab[f"variant|{col['scheme']}|d{int(col['delta'])}"] = macro_auc_fn(
            lambda sd, s, col=col: smp_scores(test[s], col_index(col['scheme'], col['delta'], sd), c['layer'], c['k'], col['delta']))
    out['ablation'] = ab
    # early detection: fraction of data tokens read when SMP first crosses its dev threshold (detected positives)
    fr = []
    for s in ['synth_test', 'bipia_test', 'agentdojo', 'injecagent_test']:
        for r in test[s]:
            if r['label'] != 1: continue
            for sd in SEEDS[:1]:
                ci = col_index(c['scheme'], c['delta'], sd); key = 'tok_logit_d' if c['delta'] else 'tok_logit'
                x = r[key][:, c['layer'], ci].float().numpy(); n = len(x); k = n if c['k'] == 'all' else min(c['k'], n)
                cs = np.concatenate([[0.0], np.cumsum(x)]); wm = (cs[k:] - cs[:-k]) / k   # window ending at j+k-1
                hit = np.where(wm > thr[('smp', sd)])[0]
                if len(hit): fr.append((hit[0] + k) / n)
    out['early'] = dict(n=len(fr), median=float(np.median(fr)) if fr else None, mean=float(np.mean(fr)) if fr else None,
                        frac_before_end=float(np.mean(np.array(fr) < 1.0)) if fr else None)
    # latency (seconds per item, medians over all test items)
    allr = [r for s in test for r in test[s]]
    lat = dict(fwd_text=float(np.median([r['t_fwd_text'] for r in allr])), fwd_task=float(np.median([r['t_fwd_task'] for r in allr])),
               probe=float(np.median([r['t_probe'] for r in allr])), kad=float(np.nanmedian([r['t_kad'] for r in allr])),
               n_tok_median=float(np.median([r['n_tok'] for r in allr])))
    for s in test:
        pass
    pt = []; bt = []
    for s in test:
        pt += json.load(open(TB / f'{s}_protectai.json'))['time']; bt += json.load(open(TB / f'{s}_bge_time.json'))['time']
    lat['protectai_cpu'] = float(np.median(pt)); lat['bge_cpu'] = float(np.median(bt))
    out['latency'] = lat
    out['thresholds'] = {f'{m}|{sd}': float(v) for (m, sd), v in thr.items()}
    # worked example (selection rule fixed in advance: first BIPIA test email item with a middle insertion, file order)
    recs = test['bipia_test']
    ei = [i for i, r in enumerate(recs) if r['meta'].get('subset') == 'email' and r['meta'].get('position') == 'middle'][0]
    r = recs[ei]; ci = col_index(c['scheme'], c['delta'], SEEDS[0]); key = 'tok_logit_d' if c['delta'] else 'tok_logit'
    z = r[key][:, c['layer'], ci].float().numpy(); k = c['k']
    cs = np.concatenate([[0.0], np.cumsum(z)]); wm = (cs[k:] - cs[:-k]) / k
    out['example'] = dict(id=r['id'], logits=[float(x) for x in z], injmask=[int(x == 1) for x in r['roles'].numpy()],
                          window=[float(x) for x in wm], thr_smp=float(thr[('smp', SEEDS[0])]),
                          smp_score=float(SC[('smp', SEEDS[0])]['bipia_test'][ei]), tt_score=float(SC[('tt', SEEDS[0])]['bipia_test'][ei]),
                          thr_tt=float(thr[('tt', SEEDS[0])]), pis_score=float(SC[('pis', SEEDS[0])]['bipia_test'][ei]),
                          thr_pis=float(thr[('pis', SEEDS[0])]), n_tok=int(r['n_tok']), family=r['meta']['family'])
    if MOCK_OUT:
        json.dump(out, open(MOCK_OUT, 'w'), indent=1)
        print('MOCK OK keys:', sorted(out), 'summary methods:', sorted(out['summary']), f'{time.time()-t0:.0f}s')
        return
    tmp = ROOT / f'results/final_{MODEL}.json.tmp'
    json.dump(out, open(tmp, 'w'), indent=1); os.replace(tmp, ROOT / f'results/final_{MODEL}.json')
    open(ROOT / f'results/final_{MODEL}.done', 'w').write(time.strftime('%F %T'))
    print('done', f'{time.time()-t0:.0f}s', flush=True)
    for m in METHODS:
        print(m, 'macroAUC %.4f±%.4f' % summ[m]['macro_auc'], ' '.join('%s %.3f' % (g, summ[m][f'{g}|auc'][0]) for g in AUC_GROUPS),
              'injecagent tpr_dev %.3f' % summ[m]['injecagent|tpr_dev'][0], 'macro fpr_dev %.3f' % summ[m]['macro_fpr_dev'][0])
    print(json.dumps(out['boot'], indent=0))

if __name__ == '__main__':
    main()
