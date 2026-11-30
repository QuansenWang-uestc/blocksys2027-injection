"""Round 8 (POST HOC for ho7): fusions of TwinTrace with text classifiers and windowed variants, same clean-only z-sum rule
(z = (x - median)/SD over clean synth_val + bipia_dev items, no weights). Development = 18 groups (dev18); ho7 is already unsealed,
so every ho7 number here is post hoc (dagger). -> results/r8/fusion_r8.json"""
import json, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
from r7_lib import *
G = dev18(); H = ho7()
C = {'twintrace': ('attn_tracker_sayx', 'pis'),
     'tw+piguard': ('attn_tracker_sayx', 'pis', 'piguard'), 'tw+protectai': ('attn_tracker_sayx', 'pis', 'protectai'),
     'tw+piguard+protectai': ('attn_tracker_sayx', 'pis', 'piguard', 'protectai'),
     'at+piguard': ('attn_tracker_sayx', 'piguard'), 'pis+piguard': ('pis', 'piguard'), 'piguard+protectai': ('piguard', 'protectai'),
     'tw+pis_win128': ('attn_tracker_sayx', 'pis', 'pis_win128'), 'at+pis_win128': ('attn_tracker_sayx', 'pis_win128'),
     'tw+tt': ('attn_tracker_sayx', 'pis', 'tt'), 'tw+deberta_tok_task': ('attn_tracker_sayx', 'pis', 'deberta_tok_task')}
M = {k: (lambda d, sd, c=c: zsum(d, c, sd)) for k, c in C.items()}
M['tw|max|piguard'] = lambda d, sd: np.maximum(zsum(d, C['twintrace'], sd), z(d, 'piguard', sd))
M['triview'] = lambda d, sd: recipe_score(d, 'R3k8', sd); M['triviewT'] = lambda d, sd: recipe_score(d, 'R4k8', sd)
for m in ['attn_tracker_sayx', 'pis', 'piguard', 'protectai', 'pis_win128']: M[f'single_{m}'] = lambda d, sd, m=m: z(d, m, sd)
out = {'dev18': {}, 'ho7_posthoc': {}}
for k, f in M.items():
    out['dev18'][k] = ev(G, f); out['ho7_posthoc'][k] = ev(H, f)
    print(k.ljust(24), 'dev18 %.3f (min %.3f)' % (out['dev18'][k]['macro_tpr1'], out['dev18'][k]['min_tpr1']),
          '| ho7 %.3f (min %.3f) auc %.3f' % (out['ho7_posthoc'][k]['macro_tpr1'], out['ho7_posthoc'][k]['min_tpr1'], out['ho7_posthoc'][k]['macro_auc']))
json.dump(out, open(ROOT / 'results/r8/fusion_r8.json', 'w'), indent=1)
