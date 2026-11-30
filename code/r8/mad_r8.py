"""Round 8 (post hoc for ho7): TwinTrace with a MAD scale (1.4826*MAD of the clean calibration scores) instead of the SD. -> results/r8/mad_r8.json"""
import json, sys, pickle
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
from r7_lib import *
import r6_lib as R6
G = dev18(); H = ho7(); MAD = {}
def zm(d, m, sd):
    if (m, sd) not in MAD:
        R6.stats(m, sd); c = np.concatenate([R6.raw(dd, m, sd)[y == 0] for dd, y in R6._CALD]); c = c[np.isfinite(c)]
        mu = np.median(c); MAD[(m, sd)] = (mu, 1.4826 * np.median(np.abs(c - mu)), np.std(c))
    mu, s, _ = MAD[(m, sd)]; x = R6.raw(d, m, sd); return (np.where(np.isfinite(x), x, mu) - mu) / s
f = lambda d, sd: zm(d, 'attn_tracker_sayx', sd) + zm(d, 'pis', sd)
out = {'dev18': ev(G, f), 'ho7': ev(H, f)}; out['scales'] = {f'{m}|{sd}': v for (m, sd), v in MAD.items()}
print('mad dev18 %.3f (min %.3f) ho7 %.3f (min %.3f)' % (out['dev18']['macro_tpr1'], out['dev18']['min_tpr1'], out['ho7']['macro_tpr1'], out['ho7']['min_tpr1']))
print({k: [round(x, 4) for x in v] for k, v in list(out['scales'].items())[:2] + list(out['scales'].items())[5:7]})
json.dump(out, open(ROOT / 'results/r8/mad_r8.json', 'w'), indent=1, default=float)
