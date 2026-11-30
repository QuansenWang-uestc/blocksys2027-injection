"""Round 6 amendment (prespec_r6b): additional comparators chosen on the 14 development groups ONLY (no ho6 data).
NOSPAN-2 / NOSPAN-3: best z-sum 2-/3-fusions over the 17 baselines EXCLUDING span-type (token-level window / pooling) detectors
{deberta_tok_task, deberta_tok, meanpool_tok, rennervate}; ranking macro TPR@1%FPR, ties by macro AUC. Fixed fusions AT+PIS and
AT+PIS+TT on dev for reference. -> results/r6/selection_r6b.json"""
import json, itertools, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from r6_lib import *
SPAN_TYPE = ['deberta_tok_task', 'deberta_tok', 'meanpool_tok', 'rennervate']
NOSPAN = [m for m in BASE if m not in SPAN_TYPE]
G = dev14(); key = lambda r: (r['macro_tpr1'], r['macro_auc'])
out = dict(span_type=SPAN_TYPE, nospan_pool=NOSPAN, nospan={}, fixed={})
for r_ in (2, 3):
    for c in itertools.combinations(NOSPAN, r_): out['nospan']['+'.join(c)] = ev(G, lambda d, sd, c=c: zsum(d, c, sd))
out['nospan2'] = max((c for c in out['nospan'] if c.count('+') == 1), key=lambda c: key(out['nospan'][c]))
out['nospan3'] = max((c for c in out['nospan'] if c.count('+') == 2), key=lambda c: key(out['nospan'][c]))
for n, c in [('at+pis', ('attn_tracker_sayx', 'pis')), ('at+pis+tt', ('attn_tracker_sayx', 'pis', 'tt'))]:
    out['fixed'][n] = ev(G, lambda d, sd, c=c: zsum(d, c, sd))
S = json.load(open(ROOT / 'results/r6/selection_r6.json'))
out['best_single'] = max(BASE, key=lambda m: key(S['singles'][m]))
for k in ['nospan2', 'nospan3']: print(k, out[k], round(out['nospan'][out[k]]['macro_tpr1'], 4), round(out['nospan'][out[k]]['min_tpr1'], 4))
for n, r in out['fixed'].items(): print(n, round(r['macro_tpr1'], 4), round(r['min_tpr1'], 4))
print('best_single', out['best_single'], 'recipe', S['recipe'], round(S['recipes'][S['recipe']]['macro_tpr1'], 4))
json.dump(out, open(ROOT / 'results/r6/selection_r6b.json', 'w'), indent=1)
