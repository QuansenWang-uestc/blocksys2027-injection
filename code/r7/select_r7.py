"""Round 7: development evidence for TwinTrace (no new choice) on the 18 development groups and on ho6 alone, and the best single
baseline on the 18 groups (macro TPR@1%FPR, ties by macro AUC). No ho7 data. -> results/r7/selection_r7.json"""
import json, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from r7_lib import *
G = dev18(); key = lambda r: (r['macro_tpr1'], r['macro_auc'])
H6 = {g: G[g] for g in HO6}
M = {'twintrace': twintrace, 'triview_R3k8': lambda d, sd: recipe_score(d, 'R3k8', sd), 'triviewT_R4k8': lambda d, sd: recipe_score(d, 'R4k8', sd)}
for m in BASE: M[f'single_{m}'] = lambda d, sd, m=m: z(d, m, sd)
out = dict(groups=list(G), dev18={k: ev(G, f) for k, f in M.items()}, ho6={k: ev(H6, f) for k, f in M.items()})
out['best_single_dev18'] = max(BASE, key=lambda m: key(out['dev18'][f'single_{m}']))
for k in ['twintrace', 'triview_R3k8', 'triviewT_R4k8', 'single_attn_tracker_sayx', 'single_pis']:
    print(k, 'dev18', round(out['dev18'][k]['macro_tpr1'], 3), round(out['dev18'][k]['min_tpr1'], 3), '| ho6', round(out['ho6'][k]['macro_tpr1'], 3))
print('best single dev18', out['best_single_dev18'])
json.dump(out, open(ROOT / 'results/r7/selection_r7.json', 'w'), indent=1)
