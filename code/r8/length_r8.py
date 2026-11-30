"""Round 8b, POST HOC on ho7 (dagger; reviewer round 8, length confound). No model is run; per-item scores and monitor token counts
(n_tok) come from results/r7/allscores, labels from data/sealed (unsealed after the single confirmation).
(1) Per source: median monitor tokens of clean vs injected untrusted text; ROC-AUC and TPR@1% of length alone (log n_tok, either
    direction; the better direction is chosen per source on the test data itself, i.e. optimistic for the length-only detector);
    Spearman correlation of each detector's score with log n_tok on clean items.
(2) Length-stratified threshold: within each source, bins = quartiles of the clean lengths; the 1%-FPR threshold is set on the clean
    items of the same bin (same rule as the main table: the floor(0.01 n)-th largest clean score), and an injected item counts as
    detected if it exceeds the threshold of its own length bin. TPR macro over sources, mean over the five probe seeds.
(3) Length-matched re-weighting: injected items are weighted so that their distribution over the clean-length deciles equals the
    clean one; TPR at the source's ordinary 1%-FPR threshold (weighted mean).
Paired differences TwinTrace - {AT, PIS-style probe, TriView} with a stratified (source x label) item bootstrap, 1000 resamples,
seed-averaged metrics, 95% percentile CI. -> results/r8/length_r8.json"""
import json, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
from r7_lib import *
from scipy.stats import spearmanr
H = ho7()
M = {'twintrace': twintrace, 'bstar': lambda d, sd: z(d, 'attn_tracker_sayx', sd), 'pis': lambda d, sd: z(d, 'pis', sd),
     'triview': lambda d, sd: recipe_score(d, 'R3k8', sd)}
def thr1(c): c = np.sort(c)[::-1]; return c[int(np.floor(.01 * len(c)))]
def strat_tpr(x, y, b, nb):
    det = []
    for k in range(nb):
        m = b == k
        if not (m & (y == 1)).any(): continue
        t = thr1(x[m & (y == 0)]); det.append(x[m & (y == 1)] > t)
    return float(np.concatenate(det).mean())
def rew_tpr(x, y, w):
    t = thr1(x[y == 0]); return float(np.sum(w[y == 1] * (x[y == 1] > t)) / np.sum(w[y == 1]))
def bins(L, y, q):
    e = np.quantile(L[y == 0], np.linspace(0, 1, q + 1)[1:-1]); return np.searchsorted(e, L, side='right')
def weights(L, y):
    b = bins(L, y, 10); w = np.ones(len(y))
    pc = np.bincount(b[y == 0], minlength=10) / (y == 0).sum(); pi = np.bincount(b[y == 1], minlength=10) / (y == 1).sum()
    w[y == 1] = np.where(pi[b[y == 1]] > 0, pc[b[y == 1]] / np.maximum(pi[b[y == 1]], 1e-12), 0); return w
out = {'per': {}}
S = {g: {k: [M[k](d, sd) for sd in SEEDS] for k in M} for g, (d, y) in H.items()}
for g, (d, y) in H.items():
    L = np.log(np.maximum(np.asarray(d['n_tok'], float), 1)); nt = np.asarray(d['n_tok'])
    a = auc(y, L); sgn = 1 if a >= 0.5 else -1
    r = dict(n_clean=int((y == 0).sum()), n_inj=int((y == 1).sum()), med_tok_clean=float(np.median(nt[y == 0])), med_tok_inj=float(np.median(nt[y == 1])),
             len_auc=float(max(a, 1 - a)), len_dir='longer' if sgn > 0 else 'shorter', len_tpr1=tpr1(y, sgn * L),
             rho_len_clean={k: float(np.mean([spearmanr(x[y == 0], L[y == 0])[0] for x in S[g][k]])) for k in M})
    b4 = bins(L, y, 4); w = weights(L, y)
    for k in M:
        r[f'tpr1_{k}'] = float(np.mean([tpr1(y, x) for x in S[g][k]]))
        r[f'strat_{k}'] = float(np.mean([strat_tpr(x, y, b4, 4) for x in S[g][k]]))
        r[f'rew_{k}'] = float(np.mean([rew_tpr(x, y, w) for x in S[g][k]]))
    out['per'][g] = r
for pre in ['tpr1', 'strat', 'rew']:
    for k in M: out[f'{pre}_{k}'] = float(np.mean([out['per'][g][f'{pre}_{k}'] for g in H]))
out['len_tpr1_macro'] = float(np.mean([out['per'][g]['len_tpr1'] for g in H])); out['len_auc_macro'] = float(np.mean([out['per'][g]['len_auc'] for g in H]))
# bootstrap
rng = np.random.default_rng(20261130); B = 1000; diffs = {(pre, c): [] for pre in ['strat', 'rew'] for c in ['bstar', 'pis', 'triview']}
pre_idx = {g: (np.where(y == 0)[0], np.where(y == 1)[0]) for g, (d, y) in H.items()}
for bi in range(B):
    vals = {(pre, k): [] for pre in ['strat', 'rew'] for k in M}
    for g, (d, y) in H.items():
        c0, c1 = pre_idx[g]; ix = np.concatenate([rng.choice(c0, len(c0)), rng.choice(c1, len(c1))])
        yy = y[ix]; L = np.log(np.maximum(np.asarray(d['n_tok'], float), 1))[ix]; b4 = bins(L, yy, 4); w = weights(L, yy)
        for k in M:
            vals[('strat', k)].append(np.mean([strat_tpr(x[ix], yy, b4, 4) for x in S[g][k]]))
            vals[('rew', k)].append(np.mean([rew_tpr(x[ix], yy, w) for x in S[g][k]]))
    for pre in ['strat', 'rew']:
        for c in ['bstar', 'pis', 'triview']: diffs[(pre, c)].append(np.mean(vals[(pre, 'twintrace')]) - np.mean(vals[(pre, c)]))
for (pre, c), v in diffs.items():
    out[f'{pre}_diff_{c}'] = out[f'{pre}_twintrace'] - out[f'{pre}_{c}']; out[f'{pre}_ci_{c}'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
json.dump(out, open(ROOT / 'results/r8/length_r8.json', 'w'), indent=1)
for g, r in out['per'].items(): print(g, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != 'rho_len_clean'}, {k: round(v, 2) for k, v in r['rho_len_clean'].items()})
print({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in out.items() if k != 'per'})
