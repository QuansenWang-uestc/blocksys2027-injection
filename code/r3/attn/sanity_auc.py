"""Quick dev-set sanity ROC-AUC per evaluation group (eval_lib.groups convention) and macro mean.
Refuses held-out sets (ho_*)."""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_common import *  # noqa
from sklearn.metrics import roc_auc_score

DEV = ['synth_val', 'bipia_dev', 'synth_test', 'bipia_test', 'agentdojo', 'injecagent_test', 'injecagent_clean']
res = {}
for method in sys.argv[1:]:
    for f in sorted(glob.glob(str(SCORE_DIR / method / '*.json'))):
        d = json.load(open(f))
        s = d.get('set')
        if s is None or s not in DEV:
            continue
        meta = {x['id']: x for x in load_set(s)}
        by = {}
        for i, sc in zip(d['ids'], d['score']):
            x = meta[i]; g = x.get('subset') or x.get('suite') or x['source']
            by.setdefault(g, ([], []))
            by[g][0].append(x['label']); by[g][1].append(sc)
        aucs = {g: float(roc_auc_score(y, sc)) for g, (y, sc) in by.items() if len(set(y)) == 2}
        res[os.path.basename(f)] = dict(method=method, set=s, seed=d['seed'], groups=aucs,
                                        macro=float(np.mean(list(aucs.values()))) if aucs else None,
                                        n=len(d['ids']), n_skipped=len(d['skipped_ids']),
                                        runtime_s_per_item=d['runtime_s_per_item'])
        print(method, os.path.basename(f), {g: round(v, 3) for g, v in aucs.items()},
              'macro', None if not aucs else round(res[os.path.basename(f)]['macro'], 3))
# pooled InjecAgent group: injecagent_test (all injected) + injecagent_clean (all clean), per method/seed
for method in sys.argv[1:]:
    for f in sorted(glob.glob(str(SCORE_DIR / method / 'injecagent_test*.json'))):
        g = f.replace('injecagent_test', 'injecagent_clean')
        if not os.path.exists(g):
            continue
        y, sc = [], []
        for ff, sn in [(f, 'injecagent_test'), (g, 'injecagent_clean')]:
            lab = {x['id']: x['label'] for x in load_set(sn)}
            d = json.load(open(ff)); sc += d['score']; y += [lab[i] for i in d['ids']]
        a = float(roc_auc_score(y, sc))
        res['pooled_' + os.path.basename(f)] = dict(method=method, set='injecagent_test+injecagent_clean', groups={'injecagent': a})
        print(method, 'injecagent pooled', os.path.basename(f), round(a, 3))
json.dump(res, open(SCORE_DIR / ('ATTN_sanity_' + '_'.join(sys.argv[1:]) + '.json'), 'w'), indent=1)
