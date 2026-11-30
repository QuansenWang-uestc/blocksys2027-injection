"""Context only: ROC-AUC of the trivial score 'number of data characters' on the dev sets (same groups as
sanity_auc.py), to show how much of an attention-mass statistic can be explained by document length.
Dev sets only; never run on ho_* sets."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_common import *  # noqa
from sklearn.metrics import roc_auc_score
res = {}
for s in ['synth_val', 'bipia_dev', 'synth_test', 'bipia_test', 'agentdojo']:
    by = {}
    for x in load_set(s):
        g = x.get('subset') or x.get('suite') or x['source']
        by.setdefault(g, ([], [])); by[g][0].append(x['label']); by[g][1].append(len(x['data']))
    res[s] = {g: float(roc_auc_score(y, v)) for g, (y, v) in by.items() if len(set(y)) == 2}
    print(s, {g: round(v, 3) for g, v in res[s].items()})
json.dump(res, open(SCORE_DIR / 'ATTN_length_reference.json', 'w'), indent=1)
