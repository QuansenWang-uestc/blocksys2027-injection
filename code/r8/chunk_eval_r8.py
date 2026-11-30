"""Round 8: chunked TwinTrace TwinTrace-C_W(t,d) = max(TwinTrace(t,d), max over chunks c of [z(-F(c)) + z(P(t,c))]) for inputs longer than W
monitor tokens (chunks of W tokens, stride W/2; same clean-only median/SD as TwinTrace, no new parameter besides W).
Evaluated on the 18 development groups and on ho7 (POST HOC, dagger), TPR@1% with each group's own clean items, mean over 5 seeds.
-> results/r8/chunk_eval_r8.json"""
import json, sys, pickle
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from r7_lib import *
import chunk_lib
def setscores(path, s, W):
    d = pickle.load(open(path, 'rb')); chunk_lib.attach(d, s)
    if W is not None and W not in d['chunk']: return None, d
    return [twintrace(d, sd) if W is None else chunk_lib.twc(d, sd, W) for sd in SEEDS], d
def groups(W):
    G = {}
    for s in ['synth_test', 'bipia_test', 'agentdojo']:
        X, d = setscores(A / f'{s}.pkl', s, W)
        if X is None: return None
        L = lab_built(s); y = np.array([L[i]['label'] for i in d['ids']]); sub = np.array([L[i]['subset'] if s == 'bipia_test' else s for i in d['ids']])
        for g in sorted(set(sub)): ix = sub == g; G[g] = ([x[ix] for x in X], y[ix])
    X1, d1 = setscores(A / 'injecagent_test.pkl', 'injecagent_test', None); X2, d2 = setscores(A / 'injecagent_clean.pkl', 'injecagent_clean', None)
    G['injecagent'] = ([np.concatenate([a, b]) for a, b in zip(X1, X2)], np.array([1] * len(d1['ids']) + [0] * len(d2['ids'])))
    for s, base in [(s, A) for s in ['ho_sep', 'ho_opi', 'ho_llmail', 'ho_adojo_live', 'ho4_sep', 'ho4_opi', 'ho4_llmail', 'ho4_adojo3b']] + [(s, A6) for s in HO6] + [(s, A7) for s in HO7]:
        X, d = setscores(base / f'{s}.pkl', s, W if s not in ('ho_sep', 'ho4_sep', 'ho4_opi', 'ho6_sep', 'ho6_opi', 'ho7_sep') else None)
        if X is None: return None
        L = lab_sealed(s); G[s] = (X, np.array([L[i]['label'] for i in d['ids']]))
    return G
out = {}
for W in [None] + chunk_lib.WS:
    G = groups(W)
    if G is None: print('W', W, 'not complete'); continue
    per = {g: dict(tpr1=float(np.mean([tpr1(y, x) for x in X])), auc=float(np.mean([auc(y, x) for x in X]))) for g, (X, y) in G.items()}
    dev = [g for g in per if not g.startswith('ho7')]; h7 = [g for g in per if g.startswith('ho7')]
    ag = ['agentdojo', 'injecagent', 'ho_adojo_live', 'ho4_adojo3b']
    r = dict(per=per, dev18=float(np.mean([per[g]['tpr1'] for g in dev])), dev18_worst=float(min(per[g]['tpr1'] for g in dev)),
             agent=float(np.mean([per[g]['tpr1'] for g in ag])), ho7=float(np.mean([per[g]['tpr1'] for g in h7])), ho7_worst=float(min(per[g]['tpr1'] for g in h7)),
             ho7_auc=float(np.mean([per[g]['auc'] for g in h7])), dev18_auc=float(np.mean([per[g]['auc'] for g in dev])))
    out[str(W)] = r
    print('W', W, {k: round(v, 3) for k, v in r.items() if k != 'per'})
    print('   ', {g: round(v['tpr1'], 3) for g, v in per.items()})
json.dump(out, open(ROOT / 'results/r8/chunk_eval_r8.json', 'w'), indent=1)
