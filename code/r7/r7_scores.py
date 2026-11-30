"""Round 7 copy (paths results/r7) of the round-6 copy of code/r3/r3_scores.py: identical scoring, but reads the ho7 caches / helper scores / text baselines from
results/r6/ and writes results/r6/allscores/<set>.pkl (the document mean-pool probe is read from results/r3).
Round 3: collect per-item detector scores for every method on every set (CPU stage).
Reads the mus1 extraction caches (results/r3/cache_base: extract.py eval with the frozen qwen3b probes;
results/r3/cache: extract_r3.py mean-pooled and windowed states), the helper score files (results/r3/scores/<method>/),
and the text-baseline files (results/text_baselines). Trains the document-label mean-pool probe (5 seeds).
Writes results/r3/allscores/<set>.pkl = {'ids': [...], 'n_tok': [...], 'scores': {(method, seed): np.array}}.
Labels are NOT read here (held-out labels stay sealed)."""
import os, sys, glob, json, pickle, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'r3'))
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

R3 = ROOT / 'results/r3'; R6 = ROOT / 'results/r7'
OUT = R6 / 'allscores'; OUT.mkdir(parents=True, exist_ok=True)
FZ = json.load(open(ROOT / 'results/frozen_config.json'))['qwen3b']
P = torch.load(ROOT / 'results/probes/qwen3b_smp_final.pt', weights_only=False); COLS = P['cols']
LAST = pickle.load(open(ROOT / 'results/probes/qwen3b_last_final.pkl', 'rb'))
SEEDS = [0, 1, 2, 3, 4]
SMP_COL = {s: [i for i, c in enumerate(COLS) if c['scheme'] == 'post0' and not c['delta'] and c['seed'] == s][0] for s in SEEDS}
LI = FZ['smp']['layer']; K = FZ['smp']['k']
DEV_SETS = ['synth_val', 'bipia_dev', 'synth_test', 'bipia_test', 'agentdojo', 'injecagent_test']

def window_max(x, k):
    x = np.asarray(x, np.float64); n = len(x)
    if k >= n: return float(x.mean())
    c = np.concatenate([[0.0], np.cumsum(x)]); return float(((c[k:] - c[:-k]) / k).max())

def lin(m, X):
    if isinstance(m, tuple):
        sc, lr = m; return lr.decision_function(sc.transform(X))
    return m.decision_function(X)

def load_shards(d):
    recs = []
    for f in sorted(glob.glob(str(d) + '/shard_*.pt')):
        if f.endswith('.tmp'): continue
        recs += torch.load(f, weights_only=False)
    return recs

def base_dir(set_name):
    ds = [d for d in glob.glob(str(R6 / f'cache_base/qwen3b_{set_name}_eval_*')) if os.path.exists(d + '/DONE') and 'limit' not in d]
    assert len(ds) == 1, (set_name, ds)
    return ds[0]

def pair_id(rid): return rid.rsplit('-', 1)[0]

def train_doc_meanpool():
    """document-label mean-pool probe: LR on mean-pooled data-token states (all candidate layers), 5 seeds."""
    f = R3 / 'probes_meanpool_doc.pkl'
    if f.exists(): return pickle.load(open(f, 'rb'))
    recs = [r for r in load_shards(R3 / 'cache/qwen3b_synth_train_r3') if not r.get('skipped')]
    lab = {x['id']: x['label'] for x in load_set('synth_train')}
    X = torch.stack([r['mean_states'] for r in recs]).float().numpy()   # [n, nL, D]
    y = np.array([lab[r['id']] for r in recs]); pid = np.array([pair_id(r['id']) for r in recs]); pids = sorted(set(pid))
    models = {}
    for s in SEEDS:
        keep = set(np.random.RandomState(s).choice(pids, int(0.8 * len(pids)), replace=False)); k = np.array([p in keep for p in pid])
        for l in range(X.shape[1]):
            sc = StandardScaler().fit(X[k, l]); lr = LogisticRegression(max_iter=1000).fit(sc.transform(X[k, l]), y[k])
            models[(s, l)] = (sc, lr)
    pickle.dump(models, open(f, 'wb')); return models

def helper_scores(set_name, ids):
    out = {}
    for d in sorted(glob.glob(str(R6 / 'scores/*'))):
        m = os.path.basename(d)
        for f in sorted(glob.glob(f'{d}/{set_name}.json')) + sorted(glob.glob(f'{d}/{set_name}.s*.json')):
            j = json.load(open(f)); s = j.get('seed'); s = 0 if s is None else int(s)
            mp = dict(zip(j['ids'], j['score']))
            out[(m, s)] = np.array([mp.get(i, np.nan) for i in ids], float)
    return out

def text_scores(set_name, ids):
    out = {}; TB = R6 / 'text_baselines'
    f = TB / f'{set_name}_protectai.json'
    if f.exists():
        d = json.load(open(f)); mp = dict(zip(d['ids'], d['score'])); out[('protectai', 0)] = np.array([mp.get(i, np.nan) for i in ids])
    f = TB / f'{set_name}_bgelr.json'
    if f.exists():
        d = json.load(open(f))
        for s in SEEDS:
            mp = dict(zip(d['ids'], d['scores'][str(s)])); out[('bge', s)] = np.array([mp.get(i, np.nan) for i in ids])
    return out

def main(sets):
    MP = train_doc_meanpool() if (R3 / 'cache/qwen3b_synth_train_r3/DONE').exists() else None
    lt, lp = FZ['tt']['layer'], FZ['pis']['layer']
    for s in sets:
        t0 = time.time()
        base = [r for r in load_shards(base_dir(s)) if not r.get('skipped')]
        have_r3 = (R6 / f'cache/qwen3b_{s}_r3/DONE').exists()
        r3 = {r['id']: r for r in load_shards(R6 / f'cache/qwen3b_{s}_r3') if not r.get('skipped')} if have_r3 else {}
        if have_r3:
            base = [r for r in base if r['id'] in r3]
        ids = [r['id'] for r in base]
        S = {}
        for sd in SEEDS:
            z = [r['tok_logit'][:, LI, SMP_COL[sd]].float().numpy() for r in base]
            S[('smp', sd)] = np.array([window_max(x, K) for x in z])
            S[('meanpool_tok', sd)] = np.array([x.mean() for x in z])
            for k in [1, 2, 4, 16, 32]:
                S[(f'smp_k{k}', sd)] = np.array([window_max(x, k) for x in z])
            Lt = torch.stack([r['last_text'] for r in base]).float().numpy(); L0 = torch.stack([r['last_task'] for r in base]).float().numpy()
            S[('tt', sd)] = lin(LAST[('tt', FZ['tt']['scale'], sd, lt)], Lt[:, lt] - L0[:, lt])
            S[('pis', sd)] = lin(LAST[('pis', FZ['pis']['scale'], sd, lp)], Lt[:, lp])
            for W in ([64, 128] if have_r3 else []):
                tt_m = LAST[('tt', FZ['tt']['scale'], sd, lt)]; pis_m = LAST[('pis', FZ['pis']['scale'], sd, lp)]
                a_tt, a_pis = [], []
                for i in ids:
                    ch = r3[i][f'win{W}'].float().numpy(); tl = r3[i]['task_last'].float().numpy()
                    a_tt.append(lin(tt_m, ch[:, 0] - tl[0][None]).max()); a_pis.append(lin(pis_m, ch[:, 1]).max())
                S[(f'tt_win{W}', sd)] = np.array(a_tt); S[(f'pis_win{W}', sd)] = np.array(a_pis)
            Xm = torch.stack([r3[i]['mean_states'] for i in ids]).float().numpy() if have_r3 else np.zeros((0, 0))
            for l in range(Xm.shape[1] if have_r3 else 0):
                S[(f'meanpool_doc_L{l}', sd)] = lin(MP[(sd, l)], Xm[:, l])
        S[('ppl_mean', 0)] = np.array([r['nll'].numpy().mean() for r in base])
        S[('ppl_w16', 0)] = np.array([window_max(r['nll'].numpy(), 16) for r in base])
        S[('kad', 0)] = np.array([r['kad'] for r in base])
        S.update(text_scores(s, ids)); S.update(helper_scores(s, ids))
        n_all = len(load_set(s))
        pickle.dump(dict(ids=ids, n_tok=[r['n_tok'] for r in base], n_skipped=n_all - len(ids), scores=S,
                         t_fwd=[r.get('t_fwd_text', np.nan) for r in base]), open(OUT / f'{s}.pkl', 'wb'))
        print(s, len(ids), 'skipped', n_all - len(ids), 'methods', len(set(m for m, _ in S)), f'{time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    main(sys.argv[1:] or DEV_SETS)
