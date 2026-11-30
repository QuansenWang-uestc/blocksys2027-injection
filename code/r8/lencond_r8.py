"""Round 8d (reviewer round 9, W5): length-conditional standardisation, clean-only. Development evidence; ho7 numbers POST HOC (dagger).
For each view and probe seed, the clean items of the fixed calibration set (synth_val + bipia_dev clean, the same set that defines the
ordinary z-scale) are split into K bins of log monitor tokens (quantile edges); each bin gets its own median and SD, and a score is
standardised with the statistics of its length bin (items outside the calibration range use the edge bin). K = 2, 3, 5 and 10 are reported.
TwinTrace-LC = z_len(AT) + z_len(PIS). Evaluated like complement_r8.py: dev18 and ho7 macro / worst TPR@1% (per-source threshold),
and the appended-text sets (threshold from the unpadded clean synth_test items; clean FPR and TPR after appending 100/400/1600 words;
length-matched TPR@1%). No attack data, no ho7 data enter the variant. -> results/r8/lencond_r8.json"""
import json, sys, pickle
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'r7'))
from r7_lib import *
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
def ntok(d): return np.log(np.maximum(np.asarray(d['n_tok'], float), 1))
CAL = []
for s in ['synth_val', 'bipia_dev']:
    d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); CAL.append((d, np.array([L[i]['label'] for i in d['ids']])))
def fit(K):
    P = {}
    for m in [AT, PI]:
        for sd in SEEDS:
            xs, ls = [], []
            for d, y in CAL:
                x = raw(d, m, sd); ok = (y == 0) & np.isfinite(x); xs.append(x[ok]); ls.append(ntok(d)[ok])
            x = np.concatenate(xs); l = np.concatenate(ls); e = np.quantile(l, np.linspace(0, 1, K + 1)[1:-1]); b = np.searchsorted(e, l, side='right')
            P[(m, sd)] = (e, np.array([np.median(x[b == k]) for k in range(K)]), np.array([np.std(x[b == k]) or 1.0 for k in range(K)]))
    return P
out = {}
for K in (2, 3, 5, 10):
    P = fit(K)
    def zlen(d, m, sd, P=P):
        e, mu, sg = P[(m, sd)]; b = np.searchsorted(e, ntok(d), side='right'); x = raw(d, m, sd); x = np.where(np.isfinite(x), x, mu[b]); return (x - mu[b]) / sg[b]
    f = lambda d, sd, zlen=zlen: zlen(d, AT, sd) + zlen(d, PI, sd)
    out[f'K{K}'] = r = {'dev18': ev(G, f), 'ho7': ev(H, f), 'cal_len_range_tokens': [float(np.exp(min(ntok(d)[y == 0].min() for d, y in CAL))), float(np.exp(max(ntok(d)[y == 0].max() for d, y in CAL)))]}
    D = {}
    for Lw, s in [(0, 'synth_test'), (100, 'synth_test_suf100'), (400, 'synth_test_suf400'), (1600, 'synth_test_suf1600')]:
        d = pickle.load(open(A / f'{s}.pkl', 'rb')); L = lab_built(s); D[Lw] = (d, np.array([L[i]['label'] for i in d['ids']]))
    for name, fn in [('lc', f), ('twintrace', twintrace)]:
        dl = {}
        for Lw, (d, y) in D.items():
            t, fp, lm = [], [], []
            for sd in SEEDS:
                d0, y0 = D[0]; x0 = fn(d0, sd); c = np.sort(x0[y0 == 0])[::-1]; thr = c[int(np.floor(.01 * len(c)))]; x = fn(d, sd)
                t.append((x[y == 1] > thr).mean()); fp.append((x[y == 0] > thr).mean()); lm.append(tpr1(y, x))
            dl[Lw] = dict(tpr=float(np.mean(t)), fpr=float(np.mean(fp)), tpr_lm=float(np.mean(lm)))
        r[f'dil_{name}'] = dl
    print(K, 'dev18 %.3f (min %.3f) ho7 %.3f (min %.3f)' % (r['dev18']['macro_tpr1'], r['dev18']['min_tpr1'], r['ho7']['macro_tpr1'], r['ho7']['min_tpr1']), r['cal_len_range_tokens'])
    for name in ['lc', 'twintrace']: print('  ', name, {Lw: (round(v['tpr'], 3), round(v['fpr'], 3), round(v['tpr_lm'], 3)) for Lw, v in r[f'dil_{name}'].items()})
json.dump(out, open(ROOT / 'results/r8/lencond_r8.json', 'w'), indent=1, default=float)
