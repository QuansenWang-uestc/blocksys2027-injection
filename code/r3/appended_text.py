"""Appended benign text (development): synth_test and its versions with 100/400/1600 benign words appended after the
data (clean and injected items alike). Per method and length: ROC-AUC against the clean items of the same set, TPR at the
transferred development threshold (results/r3/metrics_dev.json thr_dev per seed), and FPR at that threshold.
Mean over seeds. Output results/r3/appended_text_dev.json"""
import json, pickle
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'

def fast_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

MD = json.load(open(ROOT / 'results/r3/metrics_dev.json'))['summary']
MD.update({k: v for k, v in json.load(open(ROOT / 'results/r3/metrics_dev10.json'))['summary'].items() if k in ('triview', 'pis')})   # round 4: TriView and the summary view (same calibration threshold rule)
METH = ['triview', 'spanfocus', 'smp', 'attn_tracker_sayx', 'pis', 'tt', 'piguard', 'deberta_tok']
out = {}
for L, s in [(0, 'synth_test'), (100, 'synth_test_suf100'), (400, 'synth_test_suf400'), (1600, 'synth_test_suf1600')]:
    d = pickle.load(open(A / f'{s}.pkl', 'rb'))
    lab = {json.loads(l)['id']: json.loads(l)['label'] for l in open(ROOT / f'data/built/{s}.jsonl')}
    y = np.array([lab[i] for i in d['ids']]); out[L] = {'n': [int((y == 0).sum()), int((y == 1).sum())]}
    for m in METH:
        if m not in MD: continue
        seeds = sorted(sd for (mm, sd) in d['scores'] if mm == m)
        if not seeds: continue
        r = dict(auc=[], tpr_dev=[], fpr_dev=[])
        for sd in seeds:
            x = np.asarray(d['scores'][(m, sd)], float); x = np.where(np.isfinite(x), x, -1e9)
            t = MD[m]['_per_seed'][sd if len(MD[m]['_per_seed']) > 1 else 0]['thr_dev']
            r['auc'].append(fast_auc(y, x)); r['tpr_dev'].append((x[y == 1] > t).mean()); r['fpr_dev'].append((x[y == 0] > t).mean())
        out[L][m] = {k: float(np.mean(v)) for k, v in r.items()}
json.dump(out, open(ROOT / 'results/r3/appended_text_dev.json', 'w'), indent=1)
for L in out:
    print(L, out[L]['n'], {m: (round(v['auc'], 3), round(v['tpr_dev'], 3), round(v['fpr_dev'], 3)) for m, v in out[L].items() if m != 'n'})
