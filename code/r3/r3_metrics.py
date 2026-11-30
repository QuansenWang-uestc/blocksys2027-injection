"""Round 3 metrics from results/r3/allscores/<set>.pkl.
  r3_metrics.py dev            development pool (old dev + old test sets; all are development data in round 3)
  r3_metrics.py confirm        held-out confirmation (sealed labels; guarded: prespec hash + run-once marker)
Metrics per group: ROC-AUC, TPR at 1% FPR (threshold from the group's own clean items), FPR/TPR at the transferred
development threshold (1% FPR on synth_val + bipia_dev clean items), and conformal per-family calibration
(threshold = max score of n clean calibration items of the same group; realised FPR/TPR on the rest).
Seeded methods: mean and sd over 5 seeds. Paired stratified bootstrap of macro differences SMP - baseline, Holm."""
import os, sys, json, pickle, hashlib, time
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import *

R3 = ROOT / 'results/r3'; A = R3 / 'allscores'
MODE = sys.argv[1]
NB = 2000 if MODE in ('confirm', 'confirm4') else int(os.environ.get('NBOOT', 2000))

def fast_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def thr_at(clean, fpr=0.01):
    c = np.sort(clean)[::-1]; k = int(np.floor(fpr * len(c))); return c[k] if k < len(c) else -np.inf

def tpr1(y, s):
    t = thr_at(s[y == 0]); return (s[y == 1] > t).mean()

def load(set_name, labels):
    d = pickle.load(open(A / f'{set_name}.pkl', 'rb'))
    y = np.array([labels[i]['label'] for i in d['ids']]); d['y'] = y
    d['meta'] = [labels[i] for i in d['ids']]
    return d

def dev_labels(s):
    return {x['id']: x for x in load_set(s)}

def group_of(m, set_name):
    if set_name.startswith('synth'): return 'synth' if set_name == 'synth_test' else set_name
    if m['source'] == 'bipia': return ('bipia_' if set_name == 'bipia_test' else 'devbipia_') + m['subset']
    return m['source'] if 'source' in m else set_name.replace('ho_', '')

def methods_of(D):
    ms = {}
    for d in D.values():
        for (m, s) in d['scores']:
            ms.setdefault(m, set()).add(s)
    # keep methods present on every set with all their seeds
    keep = {}
    for m, ss in ms.items():
        if all(all((m, s) in d['scores'] for s in ss) for d in D.values()):
            keep[m] = sorted(ss)
    return keep

def main():
    t0 = time.time()
    cal_sets = ['synth_val', 'bipia_dev']
    if MODE == 'dev':
        eval_sets = ['synth_test', 'bipia_test', 'agentdojo', 'injecagent_test'] + [x for x in os.environ.get('EXTRA', '').split(',') if x]
        labels = {s: dev_labels(s) for s in cal_sets + eval_sets}
    elif MODE == 'dev10':   # round 4: the round-3 held-out sets are development data after their single confirmatory run
        assert (R3 / 'confirm.done').exists()
        eval_sets = ['synth_test', 'bipia_test', 'agentdojo', 'injecagent_test', 'injecagent_clean', 'ho_sep', 'ho_opi', 'ho_llmail', 'ho_adojo_live']
        labels = {s: dev_labels(s) for s in cal_sets + eval_sets[:5]}
        for s in eval_sets[5:]:
            labels[s] = {json.loads(l)['id']: dict(label=json.loads(l)['label'], source=s.replace('ho_', ''), subset=json.loads(l).get('subset', ''))
                         for l in open(ROOT / f'data/sealed/{s}_labels.jsonl')}
    elif MODE == 'confirm4':   # round 4 fresh held-out confirmation of TriView
        spec = open(ROOT / 'experiments/prespec_r4.md', 'rb').read()
        h = [l.split()[1] for l in open(ROOT / 'logs/prereg_hash.txt') if l.startswith('sha256_r4 ')][0]
        assert hashlib.sha256(spec).hexdigest() == h, 'prespec_r4 changed'
        done = R3 / 'confirm4.done'
        if done.exists() and not os.environ.get('MOCK_OUT'): sys.exit('round-4 confirmatory analysis already run')
        eval_sets = ['ho4_sep', 'ho4_opi', 'ho4_llmail'] + (['ho4_adojo3b'] if (A / 'ho4_adojo3b.pkl').exists() else [])
        labels = {s: dev_labels(s) for s in cal_sets}
        for s in eval_sets:
            src = os.environ.get('MOCK_LABELS_DIR')
            f = (f'{src}/MOCK_{s}_labels.jsonl' if src else ROOT / f'data/sealed/{s}_labels.jsonl')
            labels[s] = {json.loads(l)['id']: dict(label=json.loads(l)['label'], source=s.replace('ho4_', ''), subset=json.loads(l).get('subset', ''),
                                                   meta=json.loads(l).get('meta', {})) for l in open(f)}
    else:
        spec = open(ROOT / 'experiments/prespec_r3.md', 'rb').read()
        h = [l.split()[1] for l in open(ROOT / 'logs/prereg_hash.txt') if l.startswith('sha256_r3 ')][0]
        assert hashlib.sha256(spec).hexdigest() == h, 'prespec changed'
        done = R3 / 'confirm.done'
        if done.exists() and not os.environ.get('MOCK_OUT'): sys.exit('confirmatory analysis already run')
        eval_sets = ['ho_sep', 'ho_opi', 'ho_llmail'] + (['ho_adojo_live'] if (A / 'ho_adojo_live.pkl').exists() else [])
        labels = {s: dev_labels(s) for s in cal_sets}
        for s in eval_sets:
            lab = {}
            src = os.environ.get('MOCK_LABELS_DIR')
            f = (f'{src}/MOCK_{s}_labels.jsonl' if src else ROOT / f'data/sealed/{s}_labels.jsonl')
            for l in open(f):
                x = json.loads(l); lab[x['id']] = dict(label=x['label'], source=s.replace('ho_', ''), subset=x.get('subset', ''), meta=x.get('meta', {}))
            labels[s] = lab
    D = {s: load(s, labels[s]) for s in cal_sets + eval_sets}
    # a group must live in one set: merge the clean InjecAgent counterparts into injecagent_test
    if 'injecagent_clean' in D and 'injecagent_test' in D:
        a, b = D['injecagent_test'], D.pop('injecagent_clean'); eval_sets.remove('injecagent_clean')
        common_keys = set(a['scores']) & set(b['scores'])
        a['scores'] = {k: np.concatenate([np.asarray(a['scores'][k]), np.asarray(b['scores'][k])]) for k in common_keys}
        for k in ['ids', 'n_tok', 'meta']: a[k] = list(a[k]) + list(b[k])
        a['y'] = np.concatenate([a['y'], b['y']]); a['n_skipped'] += b['n_skipped']
    M = methods_of(D)
    if MODE in ('confirm', 'confirm4'):   # every pre-specified method must be scored on every held-out item set
        REQ = (['triview'] if MODE == 'confirm4' else []) + ['spanfocus', 'smp', 'deberta_tok_task', 'deberta_tok', 'rennervate', 'attn_tracker_sayx', 'attn_tracker', 'tt', 'tt_win128',
               'pis', 'pis_win128', 'meanpool_doc_L4', 'meanpool_tok', 'piguard', 'protectai', 'bge', 'ppl_w16', 'ppl_mean', 'kad']
        miss = [m for m in REQ if m not in M]
        assert not miss, f'missing pre-specified methods: {miss}'
        for s in eval_sets:
            for m in REQ:
                for sd in M[m]:
                    x = np.asarray(D[s]['scores'][(m, sd)], float)
                    assert np.isfinite(x).mean() > 0.99, f'{m} seed {sd} has non-finite scores on {s}'
    if MODE in ('confirm', 'confirm4'):   # round 4: the confirmatory runs cannot be narrowed or re-referenced by environment variables
        REF = 'spanfocus' if MODE == 'confirm' else 'triview'; BOOT = [m for m in M if m != REF]
    else:
        if os.environ.get('METHODS'):
            M = {m: v for m, v in M.items() if m in os.environ['METHODS'].split(',')}
        REF = os.environ.get('REF', 'smp')
        BOOT = [m for m in M if m != REF and (not os.environ.get('BOOT_METHODS') or m in os.environ['BOOT_METHODS'].split(','))]
    # groups
    G = {}
    for s in eval_sets:
        for i, m in enumerate(D[s]['meta']):
            G.setdefault(group_of(m, s), (s, []))[1].append(i)
    G = {g: (s, np.array(ix)) for g, (s, ix) in G.items()}
    auc_groups = [g for g, (s, ix) in G.items() if 0 < D[s]['y'][ix].mean() < 1]
    out = dict(mode=MODE, n={g: dict(total=len(ix), pos=int(D[s]['y'][ix].sum()), med_tok=float(np.median(np.array(D[s]['n_tok'])[ix])))
                             for g, (s, ix) in G.items()},
               skipped={s: D[s]['n_skipped'] for s in eval_sets}, auc_groups=auc_groups, methods={m: v for m, v in M.items()})
    # per method / seed metrics
    res = {}
    for m, seeds in M.items():
        per = []
        for sd in seeds:
            dclean = np.concatenate([D[s]['scores'][(m, sd)][D[s]['y'] == 0] for s in cal_sets])
            dclean = dclean[np.isfinite(dclean)]
            t = thr_at(dclean)
            row = dict(thr_dev=float(t))
            for g, (s, ix) in G.items():
                y = D[s]['y'][ix]; x = D[s]['scores'][(m, sd)][ix]
                x = np.where(np.isfinite(x), x, np.nanmin(x) if np.isfinite(x).any() else 0)
                row[f'{g}|tpr_dev'] = float((x[y == 1] > t).mean()) if (y == 1).any() else np.nan
                if g in auc_groups:
                    row[f'{g}|auc'] = float(fast_auc(y, x)); row[f'{g}|tpr1'] = float(tpr1(y, x))
                    row[f'{g}|fpr_dev'] = float((x[y == 0] > t).mean())
            for k in ['auc', 'tpr1', 'fpr_dev']:
                row[f'macro_{k}'] = float(np.mean([row[f'{g}|{k}'] for g in auc_groups]))
            row['macro_tpr_dev'] = float(np.mean([row[f'{g}|tpr_dev'] for g in G]))
            row['max_fpr_dev'] = float(np.max([row[f'{g}|fpr_dev'] for g in auc_groups]))
            per.append(row)
        res[m] = {k: [float(np.mean([r[k] for r in per])), float(np.std([r[k] for r in per]))] for k in per[0]}
        res[m]['_per_seed'] = per
    out['summary'] = res
    print('metrics', f'{time.time()-t0:.0f}s', flush=True)
    # conformal per-family calibration: threshold = max of n clean items from the same group (expected FPR <= 1/(n+1))
    rng = np.random.RandomState(7); cal = {}
    for m, seeds in M.items():
        cal[m] = {}
        for n in [20, 50, 100]:
            fprs, tprs = [], []
            for g in auc_groups:
                s, ix = G[g]; y = D[s]['y'][ix]
                c_idx = np.where(y == 0)[0]; p_idx = np.where(y == 1)[0]
                if len(c_idx) <= n + 10: continue
                fg, tg = [], []
                for rep in range(200):
                    sd = seeds[rep % len(seeds)]; x = D[s]['scores'][(m, sd)][ix]
                    perm = rng.permutation(c_idx); calib, rest = perm[:n], perm[n:]
                    t = np.nanmax(x[calib]); fg.append((x[rest] > t).mean()); tg.append((x[p_idx] > t).mean())
                fprs.append(np.mean(fg)); tprs.append(np.mean(tg))
            if fprs:
                cal[m][n] = dict(macro_fpr=float(np.mean(fprs)), macro_tpr=float(np.mean(tprs)), max_group_fpr=float(np.max(fprs)), n_groups=len(fprs))
    out['conformal'] = cal
    # paired stratified bootstrap on seed-averaged macro AUC / TPR@1%FPR
    rng = np.random.RandomState(12345)
    ref = REF; base = BOOT
    bs = {k: {m: [] for m in base} for k in ['auc', 'tpr1']}
    cache = {}
    for b in range(NB):
        samp = {}
        for g in auc_groups:
            s, ix = G[g]; y = D[s]['y'][ix]
            p = np.where(y == 1)[0]; c = np.where(y == 0)[0]
            samp[g] = np.concatenate([rng.choice(p, len(p)), rng.choice(c, len(c))])
        def macro(m, k):
            vals = []
            for g in auc_groups:
                s, ix = G[g]; jj = ix[samp[g]]; y = D[s]['y'][jj]
                v = []
                for sd in M[m]:
                    x = D[s]['scores'][(m, sd)][jj]
                    x = np.where(np.isfinite(x), x, -1e9)
                    v.append(fast_auc(y, x) if k == 'auc' else tpr1(y, x))
                vals.append(np.mean(v))
            return np.mean(vals)
        r = {k: macro(ref, k) for k in ['auc', 'tpr1']}
        for m in base:
            for k in ['auc', 'tpr1']:
                bs[k][m].append(r[k] - macro(m, k))
        if b == 99: print('bootstrap 100 done', f'{time.time()-t0:.0f}s', flush=True)
    boot = {}
    for k in ['auc', 'tpr1']:
        pv = {}
        for m in base:
            v = np.array(bs[k][m]); pv[m] = max((np.sum(v <= 0) + 1) / (len(v) + 1), 0)
            boot.setdefault(k, {})[m] = dict(mean=float(v.mean()), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), p=float(pv[m]))
        order = sorted(pv, key=pv.get); adj = {}; run = 0
        for i, m in enumerate(order):
            run = max(run, min(1, (len(order) - i) * pv[m])); adj[m] = run
        for m in base: boot[k][m]['p_holm'] = float(adj[m])
    out['boot'] = boot; out['nboot'] = NB; out['ref'] = REF
    dest = os.environ.get('MOCK_OUT') or str(R3 / f'metrics_{MODE}.json')
    json.dump(out, open(dest, 'w'), indent=1)
    if MODE in ('confirm', 'confirm4') and not os.environ.get('MOCK_OUT'):
        open(R3 / ('confirm.done' if MODE == 'confirm' else 'confirm4.done'), 'w').write(time.strftime('%F %T'))
    print('wrote', dest, f'{time.time()-t0:.0f}s')
    for m in sorted(M, key=lambda m: -res[m]['macro_auc'][0]):
        print(f"{m:22s} AUC {res[m]['macro_auc'][0]:.3f}±{res[m]['macro_auc'][1]:.3f}  TPR1 {res[m]['macro_tpr1'][0]:.3f}  "
              f"FPRdev {res[m]['macro_fpr_dev'][0]:.3f} max {res[m]['max_fpr_dev'][0]:.3f}  TPRdev {res[m]['macro_tpr_dev'][0]:.3f}  "
              f"conf100 {cal[m].get(100, {}).get('macro_tpr', float('nan')):.3f}/{cal[m].get(100, {}).get('macro_fpr', float('nan')):.3f}")

if __name__ == '__main__':
    main()
