"""Development-only design comparison of fusion variants (it2 decision, reproducible version).
Each view is standardized with the median/SD of its clean calibration items (synth_val + bipia_dev), as in r3_fuse.py.
Variants: single views, equal-weight sums with different partners, max of z-scores, unequal weights.
Macro ROC-AUC and TPR@1%FPR over the development AUC groups (seed-averaged). Output results/r3/fusion_variants_dev.json"""
import json, pickle, sys, os
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'
SEEDS = [0, 1, 2, 3, 4]

def fast_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def thr_at(clean, fpr=0.01):
    c = np.sort(clean)[::-1]; k = int(np.floor(fpr * len(c))); return c[k] if k < len(c) else -np.inf

def load(s):
    d = pickle.load(open(A / f'{s}.pkl', 'rb'))
    it = {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/built/{s}.jsonl')}
    return d, [it[i] for i in d['ids']]

def get(d, m, sd):
    k = (m, sd) if (m, sd) in d['scores'] else (m, 0)
    x = np.asarray(d['scores'][k], float); return x

def main():
    cal = [load(s) for s in ['synth_val', 'bipia_dev']]
    views = ['smp', 'attn_tracker_sayx', 'attn_tracker', 'tt', 'pis']
    P = {}
    for sd in SEEDS:
        for m in views:
            c = np.concatenate([get(d, m, sd)[np.array([x['label'] for x in it]) == 0] for d, it in cal]); c = c[np.isfinite(c)]
            P[(m, sd)] = (np.median(c), np.std(c))
    groups = []
    for s in ['synth_test', 'bipia_test', 'agentdojo', 'injecagent_test']:
        d, it = load(s)
        if s == 'injecagent_test':
            dc, itc = load('injecagent_clean'); it = it + itc
            d = dict(scores={k: np.concatenate([np.asarray(d['scores'][k]), np.asarray(dc['scores'][k])]) for k in set(d['scores']) & set(dc['scores'])})
        key = [x.get('subset', '') if s == 'bipia_test' else s for x in it]
        for g in sorted(set(key)):
            ix = np.array([k == g for k in key]); groups.append((f'{s}:{g}', d, np.array([x['label'] for x in it])[ix], ix))
    def z(d, m, sd, ix):
        x = get(d, m, sd)[ix]; c, sc = P[(m, sd)]; return np.where(np.isfinite(x), (x - c) / sc, 0.0)
    V = {'span view (SMP)': lambda d, sd, ix: z(d, 'smp', sd, ix),
         'focus view (AT, Say xxxxxx)': lambda d, sd, ix: z(d, 'attn_tracker_sayx', sd, ix),
         'SpanFocus: z(SMP)+z(AT)': lambda d, sd, ix: z(d, 'smp', sd, ix) + z(d, 'attn_tracker_sayx', sd, ix),
         'max(z(SMP), z(AT))': lambda d, sd, ix: np.maximum(z(d, 'smp', sd, ix), z(d, 'attn_tracker_sayx', sd, ix)),
         'z(SMP)+0.5 z(AT)': lambda d, sd, ix: z(d, 'smp', sd, ix) + 0.5 * z(d, 'attn_tracker_sayx', sd, ix),
         'z(SMP)+2 z(AT)': lambda d, sd, ix: z(d, 'smp', sd, ix) + 2 * z(d, 'attn_tracker_sayx', sd, ix),
         'z(SMP)+z(AT, task instr.)': lambda d, sd, ix: z(d, 'smp', sd, ix) + z(d, 'attn_tracker', sd, ix),
         'z(SMP)+z(TaskTracker)': lambda d, sd, ix: z(d, 'smp', sd, ix) + z(d, 'tt', sd, ix),
         'z(AT)+z(TaskTracker)': lambda d, sd, ix: z(d, 'attn_tracker_sayx', sd, ix) + z(d, 'tt', sd, ix)}
    out = {}
    for name, f in V.items():
        aucs, tprs = [], []
        for sd in SEEDS:
            a, t = [], []
            for g, d, y, ix in groups:
                if not (0 < y.mean() < 1): continue
                x = f(d, sd, ix); a.append(fast_auc(y, x)); t.append((x[y == 1] > thr_at(x[y == 0])).mean())
            aucs.append(np.mean(a)); tprs.append(np.mean(t))
        out[name] = dict(macro_auc=float(np.mean(aucs)), macro_tpr1=float(np.mean(tprs)))
        print(f'{name:32s} AUC {np.mean(aucs):.3f}  TPR1 {np.mean(tprs):.3f}')
    json.dump(out, open(ROOT / 'results/r3/fusion_variants_dev.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
