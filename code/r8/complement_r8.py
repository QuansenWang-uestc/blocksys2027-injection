"""Round 8 (development evidence; ho7 numbers POST HOC): (1) complementarity of the two views: Spearman correlation of z(AT) and
z(PIS) on clean and on injected items per group, and error overlap at each view's own 1%-FPR threshold (share of one view's misses
that the other view catches); (2) alternative combination rules: learned logistic fusion of the two z-scores fitted on the labelled
synthetic validation set (uses attack data), Fisher and min-p combinations of per-view p-values against the clean calibration set
(clean-only), max of z; (3) length-residualised standardisation: per view, regress the clean calibration scores on log(#tokens)
and standardise the residual (clean-only), evaluated on dev18, ho7 and the appended-text sets. -> results/r8/complement_r8.json"""
import json, sys, pickle
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
from r7_lib import *
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
G = dev18(); H = ho7()
def _attach_ntok(G):
    for s in ['synth_test', 'bipia_test', 'agentdojo']:
        d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); sub = np.array([L[i]['subset'] if s == 'bipia_test' else s for i in d['ids']])
        for g in sorted(set(sub)): G[g][0]['n_tok'] = np.asarray(d['n_tok'])[sub == g]
    d1 = pickle.load(open(A / 'injecagent_test.pkl', 'rb')); d2 = pickle.load(open(A / 'injecagent_clean.pkl', 'rb'))
    G['injecagent'][0]['n_tok'] = np.concatenate([d1['n_tok'], d2['n_tok']])
    for g, (d, y) in G.items(): assert len(d['n_tok']) == len(y), g
_attach_ntok(G)
AT, PI = 'attn_tracker_sayx', 'pis'
# (1) complementarity
def comp(GG):
    r = {}
    for g, (d, y) in GG.items():
        rc, ri, cA, cP, both = [], [], [], [], []
        for sd in SEEDS:
            a = z(d, AT, sd); p = z(d, PI, sd)
            rc.append(spearmanr(a[y == 0], p[y == 0])[0]); ri.append(spearmanr(a[y == 1], p[y == 1])[0])
            def fl(x): c = np.sort(x[y == 0])[::-1]; return x > c[int(np.floor(.01 * len(c)))]
            fa, fp = fl(a)[y == 1], fl(p)[y == 1]
            cA.append(fp[~fa].mean() if (~fa).any() else np.nan); cP.append(fa[~fp].mean() if (~fp).any() else np.nan); both.append((~fa & ~fp).mean())
        r[g] = dict(rho_clean=float(np.mean(rc)), rho_inj=float(np.mean(ri)), pis_catches_at_misses=float(np.nanmean(cA)),
                    at_catches_pis_misses=float(np.nanmean(cP)), both_miss=float(np.mean(both)))
    k = list(r.values())
    return dict(per=r, rho_clean=float(np.mean([v['rho_clean'] for v in k])), rho_inj=float(np.mean([v['rho_inj'] for v in k])),
                pis_catches_at_misses=float(np.nanmean([v['pis_catches_at_misses'] for v in k])), at_catches_pis_misses=float(np.nanmean([v['at_catches_pis_misses'] for v in k])),
                both_miss=float(np.mean([v['both_miss'] for v in k])))
out = {'comp_dev18': comp(G), 'comp_ho7': comp(H)}
print('comp dev18', {k: round(v, 3) for k, v in out['comp_dev18'].items() if k != 'per'}); print('comp ho7', {k: round(v, 3) for k, v in out['comp_ho7'].items() if k != 'per'})
# (2) alternative rules
sv = pickle.load(open(A / 'synth_val.pkl', 'rb')); Ls = lab_built('synth_val'); ysv = np.array([Ls[i]['label'] for i in sv['ids']])
LR = {sd: LogisticRegression().fit(np.c_[z(sv, AT, sd), z(sv, PI, sd)], ysv) for sd in SEEDS}
out['lr_weights'] = {sd: LR[sd].coef_[0].tolist() for sd in SEEDS}
CAL = {}
for s in ['synth_val', 'bipia_dev']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); y = np.array([L[i]['label'] for i in d['ids']]); CAL[s] = (d, y)
def calv(m, sd): return np.sort(np.concatenate([z(d, m, sd)[y == 0] for d, y in CAL.values()]))
def pval(x, c): return (1 + len(c) - np.searchsorted(c, x, side='left')) / (len(c) + 1)
M = {'twintrace': twintrace,
     'learned_lr': lambda d, sd: LR[sd].decision_function(np.c_[z(d, AT, sd), z(d, PI, sd)]),
     'fisher': lambda d, sd: -2 * (np.log(pval(z(d, AT, sd), calv(AT, sd))) + np.log(pval(z(d, PI, sd), calv(PI, sd)))),
     'minp': lambda d, sd: -np.log(np.minimum(pval(z(d, AT, sd), calv(AT, sd)), pval(z(d, PI, sd), calv(PI, sd)))),
     'maxz': lambda d, sd: np.maximum(z(d, AT, sd), z(d, PI, sd))}
# (3) length-residualised standardisation (clean-only)
def ntok(d): return np.log(np.maximum(np.asarray(d['n_tok'], float), 1))
LRES = {}
for m in [AT, PI]:
    for sd in SEEDS:
        xs, ls = [], []
        for d, y in CAL.values():
            k = (m, sd) if (m, sd) in d['scores'] else (m, 0); x = np.asarray(d['scores'][k], float); ok = (y == 0) & np.isfinite(x)
            xs.append(x[ok]); ls.append(ntok(d)[ok])
        x = np.concatenate(xs); l = np.concatenate(ls); b, a = np.polyfit(l, x, 1); res = x - (a + b * l)
        LRES[(m, sd)] = (float(a), float(b), float(np.median(res)), float(np.std(res)))
def zl(d, m, sd):
    a, b, med, sg = LRES[(m, sd)]; k = (m, sd) if (m, sd) in d['scores'] else (m, 0); x = np.asarray(d['scores'][k], float)
    r = x - (a + b * ntok(d)); return (np.where(np.isfinite(r), r, med) - med) / sg
M['twintrace_lenres'] = lambda d, sd: zl(d, AT, sd) + zl(d, PI, sd)
out['lenres_coef'] = {f'{m}|{sd}': v for (m, sd), v in LRES.items()}
for k, f in M.items():
    out[f'dev18_{k}'] = ev(G, f); out[f'ho7_{k}'] = ev(H, f)
    print(k.ljust(18), 'dev18 %.3f (min %.3f) | ho7 %.3f (min %.3f)' % (out[f'dev18_{k}']['macro_tpr1'], out[f'dev18_{k}']['min_tpr1'], out[f'ho7_{k}']['macro_tpr1'], out[f'ho7_{k}']['min_tpr1']))
# appended text with length-residualised scores (needs n_tok of the padded sets)
dil = {}
D = {}
for Lw, s in [(0, 'synth_test'), (100, 'synth_test_suf100'), (400, 'synth_test_suf400'), (1600, 'synth_test_suf1600')]:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); D[Lw] = (d, np.array([L[i]['label'] for i in d['ids']]))
for k in ['twintrace', 'twintrace_lenres']:
    r = {}
    for Lw, (d, y) in D.items():
        t, fp, lm = [], [], []
        for sd in SEEDS:
            d0, y0 = D[0]; x0 = M[k](d0, sd); c = np.sort(x0[y0 == 0])[::-1]; thr = c[int(np.floor(.01 * len(c)))]; x = M[k](d, sd)
            t.append((x[y == 1] > thr).mean()); fp.append((x[y == 0] > thr).mean()); lm.append(tpr1(y, x))
        r[Lw] = dict(tpr=float(np.mean(t)), fpr=float(np.mean(fp)), tpr_lm=float(np.mean(lm)))
    dil[k] = r; print(k, {Lw: (round(v['tpr'], 3), round(v['fpr'], 3), round(v['tpr_lm'], 3)) for Lw, v in r.items()})
out['dilution'] = dil
json.dump(out, open(ROOT / 'results/r8/complement_r8.json', 'w'), indent=1, default=float)
