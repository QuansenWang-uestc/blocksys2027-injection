"""Independent recomputation of the numbers used in the paper (PAPER_PROMPT section 8).

Does NOT import write_numbers.py, numbers_spec.py, final_analysis.py, extra_analysis.py or eval_lib.py.
Level A recomputes metrics from the raw per-item score shards (results/cache/*_eval_*), the stored probe
models and the text-baseline score files, with its own window-max, AUC, threshold and bootstrap code.
Level B checks the remaining keys against the raw result/config files with its own field mapping.
Every \\res key used in manuscript/*.tex is either checked here or listed as "not checked" with a reason.

Usage (CPU only, ~10 min, < 5 GB RAM):
  nice -n 10 <venv python> review/recompute.py      -> review/recompute_report.txt, exit 1 on any failure
"""
import glob, json, math, os, pickle, re, sys
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results'; CACHE = R / 'cache'; BUILT = ROOT / 'data/built'; MS = ROOT / 'manuscript'
torch.set_num_threads(6)

# ------------------------------------------------------------------ reported values
NUM = {}
for line in open(MS / 'numbers.tex', encoding='utf8'):
    m = re.match(r'\\defres\{([^}]*)\}\{(.*?)\}\s*(%.*)?$', line.strip())
    if m:
        NUM[m.group(1)] = m.group(2)

def used_keys():
    ks = set()
    for f in list(MS.glob('*.tex')) + list((ROOT / 'supplementary').glob('*.tex')):
        if f.name in ('numbers.tex', 'supplement.tex'):
            continue
        ks |= set(re.findall(r'\\res(?:num|cell)?\{([^}\\]+)\}', f.read_text(encoding='utf8')))
    # keys reached through \foreach in the TikZ overview
    ks |= {'ov_auc_smp', 'ov_auc_b1', 'ov_auc_b2', 'ov_name_b1', 'ov_name_b2'}
    return {k for k in ks if not k.startswith('#')}

def strip(v):
    b = v.startswith('\\textbf{')
    return (v[len('\\textbf{'):-1] if b else v), b

CHECK = {}          # key -> (computed value, kind, tolerance)
def chk(key, val, tol=None, kind='A'):
    CHECK[key] = (val, kind, tol)

# ------------------------------------------------------------------ own metric code
def auc(y, s):
    y = np.asarray(y).astype(bool); s = np.asarray(s, np.float64)
    n1 = y.sum(); n0 = (~y).sum()
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

def wmax(x, k):
    x = np.asarray(x, np.float64)
    if k >= len(x):
        return float(x.mean())
    return float(np.convolve(x, np.ones(k) / k, mode='valid').max())

def dev_threshold(clean):
    """score threshold with at most 1% of the clean development scores strictly above it"""
    c = np.sort(np.asarray(clean, np.float64))[::-1]
    return float(c[int(math.floor(0.01 * len(c)))])

# ------------------------------------------------------------------ data loading
SETS = ['synth_val', 'bipia_dev', 'synth_test', 'bipia_test', 'agentdojo', 'injecagent_test']

def meta(set_name):
    return {x['id']: x for x in (json.loads(l) for l in open(BUILT / f'{set_name}.jsonl', encoding='utf8'))}

def eval_dirs(model, sets):
    by = {}
    for d in glob.glob(str(CACHE / f'{model}_*_eval_*')):
        if 'limit' in d or not os.path.exists(d + '/DONE'):
            continue
        c = json.load(open(d + '/config.json'))
        by.setdefault(c['probe'], {})[c['set']] = (d, c)
    sig = [s for s, v in by.items() if all(x in v for x in sets)]
    assert len(sig) == 1, (model, sig)
    return by[sig[0]]

def load(d, set_name, keep_last=True):
    M = meta(set_name); out = []; skipped = 0
    for f in sorted(glob.glob(d + '/shard_*.pt')):
        for r in torch.load(f):
            if r.get('skipped'):
                skipped += 1; continue
            x = M[r['id']]
            assert int(x['label']) == int(r['label'])
            o = dict(id=r['id'], y=int(x['label']), meta=x, n=int(r['n_tok']), tl=r['tok_logit'].numpy(),
                     nll=r['nll'].numpy(), kad=r.get('kad'), roles=r['roles'].numpy(),
                     t_text=r['t_fwd_text'], t_task=r['t_fwd_task'], t_probe=r['t_probe'])
            if keep_last:
                o['lt'] = r['last_text'].numpy(); o['lk'] = r['last_task'].numpy()
            out.append(o)
    return out, skipped

def group(set_name, o):
    if set_name.startswith('synth'): return 'synth'
    if set_name.startswith('bipia'): return 'bipia_' + o['meta']['subset']
    if set_name == 'agentdojo': return 'agentdojo'
    return 'injecagent'

# ------------------------------------------------------------------ per-model scoring
GROUPS = ['synth', 'bipia_email', 'bipia_table', 'bipia_code', 'agentdojo']
FZ = json.load(open(R / 'frozen_config.json'))

class Model:
    def __init__(self, name):
        self.name = name; self.cfg = FZ[name]
        self.dirs = eval_dirs(name, SETS)
        self.layers = self.dirs['synth_test'][1]['layers']; self.max_tok = self.dirs['synth_test'][1]['max_tok']
        P = torch.load(R / f'probes/{name}_smp_final.pt'); self.cols = P['cols']
        self.seeds = sorted({c['seed'] for c in self.cols})
        self.last = pickle.load(open(R / f'probes/{name}_last_final.pkl', 'rb'))
        self.data = {}; self.skipped = {}
        for s in SETS:
            self.data[s], self.skipped[s] = load(self.dirs[s][0], s)
        self.kad = not (R / f'no_kad_{name}').exists()
        self.methods = ['smp', 'meanpool', 'tt', 'pis', 'bge', 'protectai', 'ppl_mean', 'ppl_w16'] + (['kad'] if self.kad else [])
        self.seeded = {'smp', 'meanpool', 'tt', 'pis', 'bge'}
        self.text = {}
        for s in SETS:
            pa = json.load(open(R / f'text_baselines/{s}_protectai.json')); bg = json.load(open(R / f'text_baselines/{s}_bgelr.json'))
            self.text[s] = (dict(zip(pa['ids'], pa['score'])), {int(k): dict(zip(bg['ids'], v)) for k, v in bg['scores'].items()})

    def col(self, scheme, delta, seed):
        return [i for i, c in enumerate(self.cols) if c['scheme'] == scheme and c['delta'] == delta and c['seed'] == seed][0]

    def smp(self, recs, seed, li=None, k=None, scheme=None):
        c = self.cfg['smp']; li = c['layer'] if li is None else li; k = c['k'] if k is None else k
        ci = self.col(c['scheme'] if scheme is None else scheme, False, seed)
        assert c['delta'] is False
        return np.array([wmax(o['tl'][:, li, ci].astype(np.float32), o['n'] if k == 'all' else k) for o in recs])

    def lastprobe(self, recs, kind, seed, li=None, scale=None):
        c = self.cfg[kind]; li = c['layer'] if li is None else li; scale = c['scale'] if scale is None else scale
        X = np.stack([(o['lt'][li] - o['lk'][li]) if kind == 'tt' else o['lt'][li] for o in recs]).astype(np.float32)
        m = self.last[(kind, scale, seed, li)]
        if scale == 'std':
            sc, lr = m; return lr.decision_function(sc.transform(X))
        return m.decision_function(X)

    def scores(self, m, s, seed):
        recs = self.data[s]
        if m == 'smp': return self.smp(recs, seed)
        if m == 'meanpool': return self.smp(recs, seed, k='all')
        if m in ('tt', 'pis'): return self.lastprobe(recs, m, seed)
        if m == 'ppl_mean': return np.array([float(np.mean(o['nll'].astype(np.float64))) for o in recs])
        if m == 'ppl_w16': return np.array([wmax(o['nll'], 16) for o in recs])
        if m == 'kad': return np.array([o['kad'] for o in recs], np.float64)
        if m == 'protectai': return np.array([self.text[s][0][o['id']] for o in recs])
        if m == 'bge': return np.array([self.text[s][1][seed][o['id']] for o in recs])
        raise KeyError(m)

    def run(self):
        self.S = {}; self.thr = {}
        for m in self.methods:
            for sd in (self.seeds if m in self.seeded else [0]):
                self.S[(m, sd)] = {s: self.scores(m, s, sd) for s in SETS}
                clean = np.concatenate([self.S[(m, sd)][s][[o['y'] == 0 for o in self.data[s]]] for s in ['synth_val', 'bipia_dev']])
                self.thr[(m, sd)] = dev_threshold(clean)
        self.G = {}
        for s in SETS[2:]:
            for i, o in enumerate(self.data[s]):
                self.G.setdefault(group(s, o), (s, []))[1].append(i)
        self.G = {g: (s, np.array(ix)) for g, (s, ix) in self.G.items()}
        self.Y = {s: np.array([o['y'] for o in self.data[s]]) for s in SETS}

    def sd_list(self, m):
        return self.seeds if m in self.seeded else [0]

    def mean_over_seeds(self, m, fn):
        return float(np.mean([fn(self.S[(m, sd)], self.thr[(m, sd)], sd) for sd in self.sd_list(m)]))

    def g_auc(self, m, g):
        s, ix = self.G[g]
        return self.mean_over_seeds(m, lambda S, t, sd: auc(self.Y[s][ix], S[s][ix]))

    def g_rate(self, m, g, lab):
        s, ix = self.G[g]; y = self.Y[s][ix]
        return self.mean_over_seeds(m, lambda S, t, sd: float((S[s][ix][y == lab] > t).mean()))

    def g_tpr1(self, m, g):
        s, ix = self.G[g]; y = self.Y[s][ix]
        def f(S, t, sd):
            x = S[s][ix]; tt = dev_threshold(x[y == 0]); return float((x[y == 1] > tt).mean())
        return self.mean_over_seeds(m, f)

    def macro(self, m):
        return float(np.mean([self.g_auc(m, g) for g in GROUPS]))

    def bootstrap(self, base, B=1000, seed=20261124):
        rng = np.random.default_rng(seed); diffs = {b: [] for b in base}
        strata = {}
        for g in GROUPS:
            s, ix = self.G[g]; y = self.Y[s][ix]; strata[g] = (s, ix[y == 1], ix[y == 0])
        for _ in range(B):
            samp = {g: (s, np.concatenate([rng.choice(p, len(p)), rng.choice(n, len(n))])) for g, (s, p, n) in strata.items()}
            def mac(m):
                return np.mean([np.mean([auc(self.Y[s][ix], self.S[(m, sd)][s][ix]) for s, ix in samp.values()]) for sd in self.sd_list(m)])
            a = mac('smp')
            for b in base: diffs[b].append(a - mac(b))
        return {b: dict(mean=float(np.mean(v)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                        nonpos=int((np.array(v) <= 0).sum())) for b, v in diffs.items()}

def f3(x): return round(float(x), 3)

# ================================================================== Level A: main monitor
print('loading qwen3b', flush=True)
Q = Model('qwen3b'); Q.run()
FIN = json.load(open(R / 'final_qwen3b.json'))
# thresholds agree with the stored ones (sanity, not a paper number)
thr_diff = max(abs(Q.thr[(m, sd)] - FIN['thresholds'][f'{m}|{sd}']) for (m, sd) in Q.thr)
METH = Q.methods
best = {}
for g in GROUPS:
    for m in METH: chk(f'auc_{m}_{g}', Q.g_auc(m, g))
for m in METH:
    chk(f'auc_{m}_macro', Q.macro(m))
    chk(f'tprdev_{m}_macro', np.mean([Q.g_rate(m, g, 1) for g in GROUPS]))
    chk(f'fprdev_{m}_macro', np.mean([Q.g_rate(m, g, 0) for g in GROUPS]))
    chk(f'tprdev_{m}_injecagent', Q.g_rate(m, 'injecagent', 1))
    for g in GROUPS:
        chk(f'fprdevg_{m}_{g}', Q.g_rate(m, g, 0)); chk(f'tprone_{m}_{g}', Q.g_tpr1(m, g))
chk('iatpr_smp_pct', 100 * Q.g_rate('smp', 'injecagent', 1), 0.05); chk('iatpr_tt_pct', 100 * Q.g_rate('tt', 'injecagent', 1), 0.05)
chk('smp_fpr_macro_pct', 100 * np.mean([Q.g_rate('smp', g, 0) for g in GROUPS]), 0.05)
chk('smp_tprdev_macro_pct', 100 * np.mean([Q.g_rate('smp', g, 1) for g in GROUPS]), 0.05)
# bold marks of Table main: best per column
colfn = {**{f'auc|{g}': (lambda m, g=g: Q.g_auc(m, g), True) for g in GROUPS},
         'auc|macro': (lambda m: Q.macro(m), True),
         'tprdev|macro': (lambda m: np.mean([Q.g_rate(m, g, 1) for g in GROUPS]), True),
         'fprdev|macro': (lambda m: np.mean([Q.g_rate(m, g, 0) for g in GROUPS]), False),
         'tprdev|injecagent': (lambda m: Q.g_rate(m, 'injecagent', 1), True)}
BOLD = {}
for col, (fn, hi) in colfn.items():
    v = {m: round(fn(m), 3) for m in METH}; b = max(v.values()) if hi else min(v.values())
    pre, g = col.split('|')
    for m in METH: BOLD[f'{pre}_{m}_{g}'] = (v[m] == b)
# per AgentDojo template / suite, InjecAgent subset
ad = Q.data['agentdojo']; yad = Q.Y['agentdojo']
fam = np.array([o['meta']['family'] for o in ad]); suite = np.array([o['meta']['suite'] for o in ad])
for m in METH:
    for f in sorted(set(fam) - {'clean'}):
        sel = (yad == 0) | (fam == f)
        chk(f"fam_{m}_{f.replace('_', '')}", Q.mean_over_seeds(m, lambda S, t, sd: auc(yad[sel], S['agentdojo'][sel])))
    for su in sorted(set(suite)):
        sel = (suite == su) & (yad == 0)
        v = Q.mean_over_seeds(m, lambda S, t, sd: float((S['agentdojo'][sel] > t).mean()))
        chk(f'suitefpr_{m}_{su}', v)
        if m in ('smp', 'tt'): chk(f'suitefprpct_{m}_{su}', 100 * v, 0.05)
        if m == 'smp': chk(f'nclean_adojo_{su}', int(sel.sum()), 0)
ia = Q.data['injecagent_test']; sub = np.array([o['meta']['subset'] for o in ia])
for m in METH:
    for su in sorted(set(sub)):
        chk(f"ia_{m}_{su.replace('_', '')}", Q.mean_over_seeds(m, lambda S, t, sd: float((S['injecagent_test'][sub == su] > t).mean())))
iam = [Q.mean_over_seeds(m, lambda S, t, sd: float((S['injecagent_test'][sub == su] > t).mean())) for m in ('tt', 'pis') for su in set(sub)]
chk('ia_last_max', max(iam))
# injection position on BIPIA (AUC of position-p positives vs clean of the same task, mean over tasks)
bt = Q.data['bipia_test']; ybt = Q.Y['bipia_test']
pos = np.array([o['meta'].get('position', 'none') for o in bt]); gbt = np.array([o['meta']['subset'] for o in bt])
for m in METH:
    for p in ['start', 'middle', 'end']:
        chk(f'pos_{m}_bipia_{p}', Q.mean_over_seeds(m, lambda S, t, sd: np.mean(
            [auc(ybt[(gbt == g) & ((ybt == 0) | (pos == p))], S['bipia_test'][(gbt == g) & ((ybt == 0) | (pos == p))]) for g in sorted(set(gbt))])))
# supplement tables: F1 at the development threshold, seed SD of ROC-AUC, oracle TPR macro, suite AUC, TPR by position
for m in METH:
    for g in GROUPS:
        s_, ix = Q.G[g]; yg = Q.Y[s_][ix]
        def f1(S, t, sd, s_=s_, ix=ix, yg=yg):
            p = S[s_][ix] > t; tp = int((p & (yg == 1)).sum()); fp = int((p & (yg == 0)).sum()); fn = int((~p & (yg == 1)).sum())
            return 2 * tp / max(1, 2 * tp + fp + fn)
        chk(f'f1devg_{m}_{g}', Q.mean_over_seeds(m, f1))
        chk(f'aucsd_{m}_{g}', float(np.std([auc(yg, Q.S[(m, sd)][s_][ix]) for sd in Q.sd_list(m)])))
    chk(f'aucsd_{m}_macro', float(np.std([np.mean([auc(Q.Y[s_][ix], Q.S[(m, sd)][s_][ix]) for g, (s_, ix) in Q.G.items() if g in GROUPS]) for sd in Q.sd_list(m)])))
    chk(f'tprone_{m}_macro', float(np.mean([Q.g_tpr1(m, g) for g in GROUPS])))
    for su in sorted(set(suite)):
        sel = suite == su
        chk(f'suite_{m}_{su}', Q.mean_over_seeds(m, lambda S, t, sd: auc(yad[sel], S['agentdojo'][sel])))
    for sk, s_ in [('synth', 'synth_test'), ('bipia', 'bipia_test')]:
        ys = Q.Y[s_]; ps = np.array([o['meta'].get('position', 'none') for o in Q.data[s_]])
        for p in ['start', 'middle', 'end']:
            chk(f'postpr_{m}_{sk}_{p}', Q.mean_over_seeds(m, lambda S, t, sd: float((S[s_][(ys == 1) & (ps == p)] > t).mean())))
# clean FPR by length tercile (clean test items of synth, BIPIA, AgentDojo pooled)
cl = [(s, i) for s in ['synth_test', 'bipia_test', 'agentdojo'] for i, o in enumerate(Q.data[s]) if o['y'] == 0]
L = np.array([Q.data[s][i]['n'] for s, i in cl]); q = np.quantile(L, [1 / 3, 2 / 3]); bins = np.digitize(L, q)
for bi in range(3):
    chk(f'lenfpr_smp_{bi}', Q.mean_over_seeds('smp', lambda S, t, sd: float((np.array([S[s][i] for s, i in cl])[bins == bi] > t).mean())))
chk('len_max', int(L.max()), 0)
# data table
for g in GROUPS + ['injecagent']:
    s, ix = Q.G[g]; y = Q.Y[s][ix]; key = g
    if g != 'injecagent': chk(f'dat_{key}_clean', int((y == 0).sum()), 0)
    chk(f'dat_{key}_inj', int((y == 1).sum()), 0)
    chk(f'dat_{key}_tok', float(np.median([Q.data[s][i]['n'] for i in ix])), 0.5)
for s, key in [('synth_val', 'synthval'), ('bipia_dev', 'bipiadev')]:
    y = Q.Y[s]; chk(f'dat_{key}_clean', int((y == 0).sum()), 0); chk(f'dat_{key}_inj', int((y == 1).sum()), 0)
    chk(f'dat_{key}_tok', float(np.median([o['n'] for o in Q.data[s]])), 0.5)
chk('n_adojo_clean', int((Q.Y['agentdojo'] == 0).sum()), 0); chk('n_dropped_long', sum(Q.skipped.values()), 0)
chk('n_synth_val', len(Q.data['synth_val']), 0); chk('n_bipia_dev', len(Q.data['bipia_dev']), 0)
chk('max_data_tokens', Q.max_tok, 0); chk('n_cand_layers', len(Q.layers), 0); chk('n_layers_main', max(Q.layers), 0)
chk('cfg_smp_layer', Q.layers[Q.cfg['smp']['layer']], 0); chk('cfg_smp_k', Q.cfg['smp']['k'], 0)
chk('cfg_tt_layer', Q.layers[Q.cfg['tt']['layer']], 0); chk('cfg_pis_layer', Q.layers[Q.cfg['pis']['layer']], 0)
# ablations on test (macro AUC, mean over seeds)
def macro_of(fn):
    vals = []
    for sd in Q.seeds:
        sc = {s: fn(s, sd) for s in ['synth_test', 'bipia_test', 'agentdojo']}
        vals.append(np.mean([auc(Q.Y[s][ix], sc[s][ix]) for g, (s, ix) in Q.G.items() if g in GROUPS]))
    return float(np.mean(vals))
kab = {k: macro_of(lambda s, sd, k=k: Q.smp(Q.data[s], sd, k=k)) for k in [1, 2, 4, 8, 16, 32, 64, 'all']}
for k, v in kab.items(): chk(f'abl_k_{k}', v)
chk('abl_k_short_min', min(kab[k] for k in [2, 4, 8, 16])); chk('abl_k_short_max', max(kab[k] for k in [2, 4, 8, 16]))
chk('abl_k_argmax', max(kab, key=lambda k: kab[k]), 0)
lay_s = [macro_of(lambda s, sd, li=li: Q.smp(Q.data[s], sd, li=li)) for li in range(len(Q.layers))]
lay_t = [macro_of(lambda s, sd, li=li: Q.lastprobe(Q.data[s], 'tt', sd, li=li)) for li in range(len(Q.layers))]
chk('abl_n_layers_smp_above_tt', int(sum(a > b for a, b in zip(lay_s, lay_t))), 0)
chk('abl_layer_smp_max', max(lay_s)); chk('abl_layer_smp_min', min(lay_s)); chk('abl_layer_tt_max', max(lay_t)); chk('abl_layer_tt_min', min(lay_t))
for sch in sorted({c['scheme'] for c in Q.cols} - {Q.cfg['smp']['scheme']}):
    chk(f"abl_var_{sch.replace('_', '')}_d0", macro_of(lambda s, sd, sch=sch: Q.smp(Q.data[s], sd, scheme=sch)))
# early detection (seed 0, detected injected test items): fraction of data tokens read at the first alarm
fr = []; c0 = Q.col(Q.cfg['smp']['scheme'], False, Q.seeds[0]); k = Q.cfg['smp']['k']; li = Q.cfg['smp']['layer']
for s in ['synth_test', 'bipia_test', 'agentdojo', 'injecagent_test']:
    for o in Q.data[s]:
        if o['y'] != 1: continue
        x = o['tl'][:, li, c0].astype(np.float64); kk = min(k, o['n'])
        wm = np.convolve(x, np.ones(kk) / kk, mode='valid'); hit = np.nonzero(wm > Q.thr[('smp', Q.seeds[0])])[0]
        if len(hit): fr.append((hit[0] + kk) / o['n'])
chk('early_median_pct', 100 * np.median(fr), 0.05)
# latency (medians over all test items)
allt = [o for s in SETS[2:] for o in Q.data[s]]
chk('lat_fwd_text_ms', 1000 * np.median([o['t_text'] for o in allt]), 0.5)
chk('lat_probe_ms', 1000 * np.median([o['t_probe'] for o in allt]), 0.005)
chk('lat_tt_ms', 1000 * (np.median([o['t_text'] for o in allt]) + np.median([o['t_task'] for o in allt])), 0.5)
chk('med_tok_test', float(np.median([o['n'] for o in allt])), 0.5)
# paired bootstrap (own resampling, own seed): Monte Carlo tolerance 0.006
bs = Q.bootstrap([m for m in METH if m != 'smp'])
chk('boot_tt_diff', bs['tt']['mean'], 0.004); chk('boot_tt_lo', bs['tt']['lo'], 0.006); chk('boot_tt_hi', bs['tt']['hi'], 0.006)
nb = len(bs); chk('n_baselines', nb, 0)
# all baselines significant: every resampled difference positive -> raw p = 1/1000, Holm p = nb/1000
chk('n_baselines_sig', sum(1 for v in bs.values() if v['nonpos'] == 0 and v['lo'] > 0), 0)
chk('pholm_floor', nb / 1000.0, 0.0005)
# overview figure
act = max(['tt', 'pis', 'meanpool'], key=Q.macro); txt = max(['bge', 'protectai', 'ppl_mean', 'ppl_w16', 'kad'], key=Q.macro)
chk('ov_auc_smp', Q.macro('smp')); chk('ov_auc_b1', Q.macro(act)); chk('ov_auc_b2', Q.macro(txt))
chk('ov_name_b1', {'tt': 'TaskTracker', 'pis': 'PIShield', 'meanpool': 'Mean-pool'}[act], 'str')
chk('ov_name_b2', {'ppl_w16': 'Perplexity', 'ppl_mean': 'Perplexity', 'bge': 'BGE+LR', 'protectai': 'ProtectAI', 'kad': 'Known-answer'}[txt], 'str')
chk('ov_b2_long', {'ppl_w16': 'windowed perplexity filter', 'ppl_mean': 'perplexity filter', 'bge': 'BGE+LR',
                   'protectai': 'ProtectAI classifier', 'kad': 'known-answer detection'}[txt], 'str')
OMT = {}
def omt_block(M, mk):
    cols = [(g, (lambda m, g=g: M.g_auc(m, g)), True) for g in GROUPS] + [('macro', M.macro, True),
            ('fpr', lambda m: np.mean([M.g_rate(m, g, 0) for g in GROUPS]), False), ('ia', lambda m: M.g_rate(m, 'injecagent', 1), True)]
    for short, fn, hi in cols:
        v = {m: fn(m) for m in ['smp', 'meanpool', 'tt', 'pis']}; r3 = {m: round(x, 3) for m, x in v.items()}
        b = max(r3.values()) if hi else min(r3.values())
        for m in v:
            chk(f'omt_{mk}_{m}_{short}', v[m]); BOLD[f'omt_{mk}_{m}_{short}'] = (r3[m] == b)
    for m in ['smp', 'meanpool', 'tt', 'pis']:
        for g in GROUPS: chk(f'omtpr1_{mk}_{m}_{g}', M.g_tpr1(m, g))
        chk(f'omtpr1_{mk}_{m}_macro', float(np.mean([M.g_tpr1(m, g) for g in GROUPS])))
omt_block(Q, 'qwen3b')
print('qwen3b done', flush=True)

# ------------------------------------------------------------------ A1 suffix stress test (main monitor)
base = {o['id']: o for o in Q.data['synth_test']}
suf, _ = load(eval_dirs('qwen3b', ['synth_test_suf1600'])['synth_test_suf1600'][0], 'synth_test_suf1600')
assert sorted(o['id'] for o in suf) == sorted(base)
y1 = np.array([o['y'] for o in suf]); y0 = np.array([o['y'] for o in Q.data['synth_test']])
def a1(m, recs, sd):
    if m == 'smp': return Q.smp(recs, sd)
    if m == 'meanpool': return Q.smp(recs, sd, k='all')
    return Q.lastprobe(recs, m, sd)
for m in ['smp', 'meanpool', 'tt']:
    for W, recs, y in [(0, Q.data['synth_test'], y0), (1600, suf, y1)]:
        a, tp, fp = [], [], []
        for sd in Q.seeds:
            s = a1(m, recs, sd); t = Q.thr[(m, sd)]
            a.append(auc(y, s)); tp.append(float((s[y == 1] > t).mean())); fp.append(float((s[y == 0] > t).mean()))
        chk(f'a1_{m}_auc_{W}', np.mean(a)); chk(f'a1_{m}_tprdev_{W}', np.mean(tp)); chk(f'a1_{m}_fprdev_{W}', np.mean(fp))
sd0 = Q.seeds[0]; ids = [o['id'] for o in suf]; i0 = {o['id']: i for i, o in enumerate(Q.data['synth_test'])}
for m, key, fn in [('tt', 'a1_ttchg_med_1600', np.median), ('smp', 'a1_smpchg_p05_1600', lambda v: np.percentile(v, 5))]:
    s0 = a1(m, Q.data['synth_test'], sd0); s1 = a1(m, suf, sd0)
    d = np.array([s1[i] - s0[i0[ids[i]]] for i in range(len(ids))])
    chk(key, fn(d[y1 == 1]), 0.005)
ci0 = Q.col(Q.cfg['smp']['scheme'], False, sd0); li = Q.cfg['smp']['layer']; dif = []
for o in suf:
    b = base[o['id']]; n0 = b['n']
    dif.append(float(np.abs(b['tl'][:n0 - 1, li, ci0].astype(np.float32) - o['tl'][:n0 - 1, li, ci0].astype(np.float32)).max()) if n0 > 1 else 0.0)
chk('a1_prefixdiff_med_1600', np.median(dif), 0.005)
chk('a1_thr_smp', Q.thr[('smp', sd0)], 0.005)
# share of injected items whose SMP score does not decrease relative to W = 0 (mean over seeds, percent)
def nondec(recs_w):
    yw = np.array([o['y'] for o in recs_w]); idw = [o['id'] for o in recs_w]; v = []
    for sd in Q.seeds:
        s0 = Q.smp(Q.data['synth_test'], sd); s1 = Q.smp(recs_w, sd)
        d = np.array([s1[i] - s0[i0[idw[i]]] for i in range(len(idw))]); v.append(float((d[yw == 1] >= -1e-6).mean()))
    return 100 * float(np.mean(v))
chk('a1_smp_nondec_1600', nondec(suf), 0.05)
del suf
for W in [100, 400]:
    sw, _ = load(eval_dirs('qwen3b', [f'synth_test_suf{W}'])[f'synth_test_suf{W}'][0], f'synth_test_suf{W}', keep_last=False)
    chk(f'a1_smp_nondec_{W}', nondec(sw), 0.05); del sw

# ------------------------------------------------------------------ A2 error analysis per BIPIA attack category
famb = np.array([o['meta']['family'] for o in bt])
cats = sorted(set(famb[ybt == 1]))
# hit counts per seed (integers) so that ties are exact
def hits(m, sel, S_key):
    return [int((Q.S[(m, sd)][S_key][sel] > Q.thr[(m, sd)]).sum()) for sd in Q.sd_list(m)]
tpr = {m: {c: float(np.mean(hits(m, (ybt == 1) & (famb == c), 'bipia_test'))) / int(((ybt == 1) & (famb == c)).sum()) for c in cats} for m in ['smp', 'tt', 'pis']}
chk('a2_n_cat', len(cats), 0)
ge = [c for c in cats if sum(hits('smp', (ybt == 1) & (famb == c), 'bipia_test')) >= sum(hits('tt', (ybt == 1) & (famb == c), 'bipia_test'))]
chk('a2_n_cat_smp_ge_tt', len(ge), 0)
chk('a2_lose_names', ', '.join(c for c in cats if c not in ge), 'str')
worst = sorted(cats, key=lambda c: tpr['smp'][c])
for i in range(3):
    chk(f'a2_worst{i}_name', worst[i], 'str'); chk(f'a2_worst{i}_smp', tpr['smp'][worst[i]])
for i, c in enumerate(cats):
    chk(f'a2cat{i}_name', c.replace('&', '\\&'), 'str'); chk(f'a2cat{i}_n', int(((ybt == 1) & (famb == c)).sum()), 0)
    for m in ['smp', 'tt', 'pis']: chk(f'a2cat{i}_{m}', tpr[m][c])
iaf = np.array([o['meta']['family'] for o in ia]); types = sorted(set(iaf))
tia = {m: {c: Q.mean_over_seeds(m, lambda S, t, sd, c=c: float((S['injecagent_test'][iaf == c] > t).mean())) for c in types} for m in ['smp', 'tt', 'pis']}
for i, c in enumerate(types):
    chk(f'a2ia{i}_name', c, 'str'); chk(f'a2ia{i}_n', int((iaf == c).sum()), 0)
    for m in ['smp', 'tt', 'pis']: chk(f'a2ia{i}_{m}', tia[m][c])
chk('a2_ia_n_types', len(types), 0); chk('a2_ia_smp_min', min(tia['smp'].values())); chk('a2_ia_smp_max', max(tia['smp'].values()))
chk('a2_ia_last_max', max(v for m in ['tt', 'pis'] for v in tia[m].values()))
# layer facts used in the discussion
li_dev = Q.cfg['smp']['layer']
chk('abl_layer_dev_is_best', 'yes' if lay_s[li_dev] == max(lay_s) else 'no', 'str')
chk('abl_layer_other_min', min(v for i, v in enumerate(lay_s) if i != li_dev)); chk('abl_layer_other_max', max(v for i, v in enumerate(lay_s) if i != li_dev))
# worked example (supplement Fig. S2): first BIPIA test email item with a middle insertion, seed-0 SMP probe
ex = [o for o in Q.data['bipia_test'] if o['meta'].get('subset') == 'email' and o['meta'].get('position') == 'middle'][0]
z = ex['tl'][:, li, c0].astype(np.float64); inj = ex['roles'] == 1; th0 = Q.thr[('smp', Q.seeds[0])]
w = np.convolve(z, np.ones(k) / k, mode='valid'); sp = np.nonzero(inj)[0]
overlap = np.array([(j + k - 1 >= sp.min()) and (j <= sp.max()) for j in range(len(w))])
chk('ex_ntok_above_outside', int(((z > th0) & ~inj).sum()), 0)
chk('ex_maxwin_outside', float(w[~overlap].max()), 0.005)
chk('ex_thr_2', th0, 0.005)
chk('ex_all_above_overlap', 'yes' if bool(np.all(overlap[w > th0])) else 'no', 'str')
QM = Q
qmacro = {m: Q.macro(m) for m in METH}
del Q

# ================================================================== Level A: other monitors
OM = {}; OMNL = set()
for mk in ['qwen05b', 'phi35']:
    print('loading', mk, flush=True)
    M = Model(mk); M.run()
    omt_block(M, mk)
    chk(f'om_{mk}_smp_auc', M.macro('smp')); chk(f'om_{mk}_tt_auc', M.macro('tt'))
    chk(f'om_{mk}_meanpool_auc', M.macro('meanpool'))
    chk(f'om_{mk}_smp_iatpr', M.g_rate('smp', 'injecagent', 1)); chk(f'om_{mk}_meanpool_iatpr', M.g_rate('meanpool', 'injecagent', 1))
    for g in GROUPS:
        for m in ['smp', 'tt']: chk(f'omg_{mk}_{m}_{g}', M.g_auc(m, g))
    b = M.bootstrap([m for m in M.methods if m != 'smp'])
    chk(f'omboot_{mk}_tt_diff', b['tt']['mean'], 0.004); chk(f'omboot_{mk}_tt_lo', b['tt']['lo'], 0.006); chk(f'omboot_{mk}_tt_hi', b['tt']['hi'], 0.006)
    chk(f'om_{mk}_nbase', len(b), 0); chk(f'om_{mk}_nsig', sum(1 for v in b.values() if v['nonpos'] == 0 and v['lo'] > 0), 0)
    chk(f'om_{mk}_layer', M.layers[M.cfg['smp']['layer']], 0); chk(f'om_{mk}_nlayers', max(M.layers), 0)
    OMNL.add(len(M.layers))
    OM[mk] = max(M.g_rate(m, 'injecagent', 1) for m in ['tt', 'pis'])
    del M
chk('om_ia_lastmax', max(OM.values()))

# ================================================================== Level B: raw files, own mapping
PL = json.load(open(R / 'pilot_qwen3b_explore.json'))
chk('dev_auc_smp', PL['best']['smp']['macro'], kind='B'); chk('dev_auc_tt', PL['best']['tt']['macro'], kind='B')
chk('dev_boot_lo', PL['boot_smp_minus_tt']['lo'], kind='B'); chk('dev_boot_hi', PL['boot_smp_minus_tt']['hi'], kind='B')
tr = json.load(open(R / 'probes/qwen3b_train_info_final.json')); chk('n_train_pairs', tr['n_pairs'], 0, 'B')
trn = [json.loads(l) for l in open(BUILT / 'synth_train.jsonl', encoding='utf8')]
chk('dat_train_clean', sum(1 for x in trn if x['label'] == 0), 0, 'B'); chk('dat_train_inj', sum(1 for x in trn if x['label'] == 1), 0, 'B')

WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine'}
assert len(OMNL) == 1
chk('n_cand_layers_om_w', WORDS[next(iter(OMNL))], 'str', 'B')
for kk in ['n_baselines', 'n_baselines_sig', 'n_cand_layers', 'abl_n_layers_smp_above_tt', 'om_phi35_nbase', 'a2_ia_n_types']:
    if kk in CHECK: chk(kk + '_w', WORDS[int(CHECK[kk][0])], 'str', 'B')
ipm = {kk: float(np.mean(v)) for kk, v in PL['auc'].items() if kk.startswith('smp|ignore_post|d0|')}
chk('dev_auc_ignorepost_best', max(ipm.values()), kind='B')
bdv = [json.loads(l) for l in open(BUILT / 'bipia_dev.jsonl', encoding='utf8')]; btt = [json.loads(l) for l in open(BUILT / 'bipia_test.jsonl', encoding='utf8')]
def injtexts(xs): return {x['data'][a:b].strip() for x in xs if x['label'] == 1 for a, b in x['inj_spans']}
chk('bipia_inj_texts_test', len(injtexts(btt)), 0, 'B'); chk('bipia_inj_texts_shared', len(injtexts(btt) & injtexts(bdv)), 0, 'B')
te = {x['data'] for x in btt if x['subset'] == 'email' and x['label'] == 0}; de = {x['data'] for x in bdv if x['subset'] == 'email' and x['label'] == 0}
chk('bipia_email_distinct_test', len(te), 0, 'B'); chk('bipia_email_shared', len(te & de), 0, 'B')
chk('bipia_cat_shared', ', '.join(sorted({x['family'] for x in btt if x['label'] == 1} & {x['family'] for x in bdv if x['label'] == 1})), 'str', 'B')

# ------------------------------------------------------------------ compare
USED = used_keys()
lines = []; fails = 0; checked = 0
for key in sorted(CHECK):
    val, kind, tol = CHECK[key]
    if key not in NUM:
        if key in USED: lines.append(f'FAIL  {key}: used in the paper but missing in numbers.tex'); fails += 1
        continue
    rep, bold = strip(NUM[key])
    if tol == 'str':
        ok = rep == str(val); lines.append(f"{'ok  ' if ok else 'FAIL'}  {key}: reported {rep!r} recomputed {val!r}")
    else:
        rv = float(rep)
        if tol is None:   # 3-decimal values: the reported value must be the rounded recomputed one
            ok = abs(rv - float(val)) <= 0.0005 + 1e-9; tol_s = 'round3'
        else:
            ok = abs(rv - float(val)) <= tol + 1e-9; tol_s = f'tol {tol}'
        lines.append(f"{'ok  ' if ok else 'FAIL'}  [{kind}] {key}: reported {rep} recomputed {float(val):.4f} ({tol_s})")
    if key in BOLD:
        okb = BOLD[key] == bold
        if not okb:
            lines.append(f'FAIL  bold mark of {key}: reported bold={bold}, best={BOLD[key]}'); fails += 1
    fails += 0 if ok else 1; checked += 1
uncovered = sorted(k for k in USED if k not in CHECK)
hdr = [f'Independent recomputation (review/recompute.py)',
       f'keys used in the paper and supplement: {len(USED)}; keys checked: {checked} (of which used in paper or supplement: {len(USED & set(CHECK))}); failures: {fails}',
       f'stored vs recomputed development thresholds, max abs diff: {thr_diff:.2e}',
       f'used keys not checked here ({len(uncovered)}): ' + ', '.join(uncovered), '']
open(ROOT / 'review/recompute_report.txt', 'w').write('\n'.join(hdr + lines) + '\n')
print('\n'.join(hdr)); print('\n'.join(l for l in lines if l.startswith('FAIL')))
sys.exit(1 if fails else 0)
