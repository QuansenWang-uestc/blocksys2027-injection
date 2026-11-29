"""Dev-only selection for the extra monitors. The SMP configuration (scheme, delta, k, and the relative depth of
the layer) is transferred from the main monitor without tuning (SMP layer idx 3: hidden layer 12/24 for
Qwen2.5-0.5B and 16/32 for Phi-3.5-mini, nearest candidates to the main monitor's 20/36). The TT / PIS layer and
scaling are chosen by dev macro ROC-AUC (mean over seeds), which favours the baselines."""
import sys, os, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from eval_lib import *

M = sys.argv[1]
FZP = ROOT / 'results/frozen_config.json'; FZ = json.load(open(FZP))
base = FZ['qwen3b']['smp']
PF = str(ROOT / f'results/probes/{M}_smp_final.pt'); P = torch.load(PF); cols = P['cols']; nL = P['W'].shape[0]
last = pickle.load(open(ROOT / f'results/probes/{M}_last_final.pkl', 'rb'))
seeds = sorted(set(c['seed'] for c in cols))
G = []
for s in ['synth_val', 'bipia_dev']:
    items = load_set(s); recs = [r for r in load_eval(M, s, PF) if not r.get('skipped')]
    for g, idx in groups(items, recs).items():
        G.append((np.array([recs[i]['label'] for i in idx]), [recs[i] for i in idx]))
def macro(fn):
    return float(np.mean([np.mean([auc(y, fn(rs, sd)) for y, rs in G]) for sd in seeds]))
ci = lambda sd: [i for i, c in enumerate(cols) if c['seed'] == sd and c['scheme'] == base['scheme'] and c['delta'] == base['delta']][0]
SMP_LAYER = 3
smp = {SMP_LAYER: macro(lambda rs, sd: smp_scores(rs, ci(sd), SMP_LAYER, base['k'], base['delta']))}
tt = {(sc, li): macro(lambda rs, sd, sc=sc, li=li: last_scores(rs, last, 'tt', sc, sd, li)) for sc in ['raw', 'std'] for li in range(nL)}
pis = {(sc, li): macro(lambda rs, sd, sc=sc, li=li: last_scores(rs, last, 'pis', sc, sd, li)) for sc in ['raw', 'std'] for li in range(nL)}
bs = max(smp, key=smp.get); bt = max(tt, key=tt.get); bp = max(pis, key=pis.get)
FZ[M] = {'smp': dict(base, layer=bs), 'tt': {'scale': bt[0], 'layer': bt[1]}, 'pis': {'scale': bp[0], 'layer': bp[1]},
         '_dev_macro_auc': {'smp': smp[bs], 'tt': tt[bt], 'pis': pis[bp]}}
json.dump(FZ, open(FZP, 'w'), indent=1)
print(M, FZ[M])
