"""Round 8 (development data only): calibration under within-family drift. Threshold = maximum TwinTrace score of n=100 clean
inputs drawn from source A (200 draws), realized FPR on the clean inputs of source B of the same family, and TPR on B's injections.
Pairs: AgentDojo ground-truth outputs / live outputs of a 7B agent / live outputs of a 3B agent (different agents, tasks, attacks),
and, as a no-drift reference, two samples of the same benchmark (SEP, LLMail-Inject). -> results/r8/drift_r8.json"""
import json, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
from r7_lib import *
G = dev18(); rng = np.random.RandomState(20261211); out = {}
PAIRS = [('agentdojo', 'ho_adojo_live'), ('agentdojo', 'ho4_adojo3b'), ('ho_adojo_live', 'agentdojo'), ('ho_adojo_live', 'ho4_adojo3b'),
         ('ho4_adojo3b', 'agentdojo'), ('ho4_adojo3b', 'ho_adojo_live'), ('ho4_sep', 'ho6_sep'), ('ho4_llmail', 'ho6_llmail'), ('ho6_sep', 'ho6_sep'), ('ho6_llmail', 'ho6_llmail')]
for a, b in PAIRS:
    (da, ya), (db, yb) = G[a], G[b]; f_, t_ = [], []
    for r in range(200):
        ca = rng.permutation(np.where(ya == 0)[0])[:100]
        fs, ts = [], []
        for sd in SEEDS:
            xa, xb = twintrace(da, sd), twintrace(db, sd); thr = xa[ca].max()
            cb = np.where(yb == 0)[0]
            if a == b: cb = np.setdiff1d(cb, ca)
            fs.append((xb[cb] > thr).mean()); ts.append((xb[yb == 1] > thr).mean())
        f_.append(np.mean(fs)); t_.append(np.mean(ts))
    out[f'{a}->{b}'] = dict(fpr_mean=float(np.mean(f_)), fpr_p95=float(np.percentile(f_, 95)), tpr_mean=float(np.mean(t_)))
    print(f'{a}->{b}', {k: round(v, 4) for k, v in out[f"{a}->{b}"].items()})
json.dump(out, open(ROOT / 'results/r8/drift_r8.json', 'w'), indent=1)
