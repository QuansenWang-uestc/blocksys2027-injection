"""Round 7 helpers: everything from code/r6/r6_lib.py, plus the 18 development groups (dev14 + the four ho6 sources), the ho7 loader
(results/r7/allscores) and the method TwinTrace = z(attn_tracker_sayx) + z(pis) (two-sided unweighted z-sum; same standardization)."""
import sys, pickle, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'r6'))
from r6_lib import *   # noqa
A7 = ROOT / 'results/r7/allscores'
HO7 = ['ho7_sep', 'ho7_opi', 'ho7_llmail', 'ho7_spml', 'ho7_deepset', 'ho7_safeguard']
TWIN = ('attn_tracker_sayx', 'pis')
def twintrace(d, sd): return zsum(d, TWIN, sd)
def dev18():
    G = dev14()
    for s in HO6:
        d = pickle.load(open(A6 / f'{s}.pkl', 'rb')); L = lab_sealed(s); G[s] = (d, np.array([L[i]['label'] for i in d['ids']]))
    return G
def ho7(label_dir=None):
    G = {}
    for s in HO7:
        d = pickle.load(open(A7 / f'{s}.pkl', 'rb')); L = lab_sealed(s, label_dir); G[s] = (d, np.array([L[i]['label'] for i in d['ids']]))
    return G
