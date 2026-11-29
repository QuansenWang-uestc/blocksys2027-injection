"""CPU stage: train token-level SMP probes (and last-token TaskTracker / PIShield-style probes) on
synth_train activations. Seeds = random 80% subsets of the training paragraph pairs.
Usage: train_probes.py MODEL TAG --seeds 0,1 --variants ignore_post:0,post0:1 --layers all|i,j --last 1"""
import sys, os, glob, pickle, time, json, argparse
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from common import *

def train_dir(model):
    d = sorted(glob.glob(str(CACHE / f'{model}_synth_train_train_*')))
    d = [x for x in d if 'limit' not in x and os.path.exists(x + '/DONE')]
    assert len(d) == 1, d
    return d[0]

def pair_id(rid):
    return rid.rsplit('-', 1)[0]

def fold(scaler, lr):
    w = lr.coef_[0] / scaler.scale_
    b = lr.intercept_[0] - np.sum(lr.coef_[0] * scaler.mean_ / scaler.scale_)
    return w.astype(np.float32), np.float32(b)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('tag')
    ap.add_argument('--seeds', default='0'); ap.add_argument('--variants', default='ignore_post:0')
    ap.add_argument('--layers', default='all'); ap.add_argument('--last', type=int, default=1)
    a = ap.parse_args()
    t0 = time.time(); d = train_dir(a.model)
    shards = sorted(glob.glob(d + '/shard_*.pt')); shards = [s for s in shards if '_L' not in os.path.basename(s)]
    recs = []
    for f in shards:
        recs += [r for r in torch.load(f) if not r.get('skipped')]
    nL, D = recs[0]['last_text'].shape
    layers = list(range(nL)) if a.layers == 'all' else [int(x) for x in a.layers.split(',')]
    seeds = [int(x) for x in a.seeds.split(',')]
    variants = [(v.split(':')[0], bool(int(v.split(':')[1]))) for v in a.variants.split(',')]
    pids = sorted(set(pair_id(r['id']) for r in recs))
    R = np.concatenate([r['tok_roles'].numpy() for r in recs])
    rec_of_tok = np.concatenate([np.full(len(r['tok_roles']), i) for i, r in enumerate(recs)])
    L0 = torch.stack([r['last_task'] for r in recs]).float().numpy()   # [nrec, nL, D]
    Lt = torch.stack([r['last_text'] for r in recs]).float().numpy()
    yrec = np.array([r['label'] for r in recs])
    print(a.model, 'records', len(recs), 'pairs', len(pids), 'tokens', len(R), 'inj tokens', (R == 1).sum(), flush=True)
    cols = [dict(seed=s, scheme=sc, delta=dl) for s in seeds for (sc, dl) in variants]
    C = len(cols)
    W = np.zeros((nL, D, C), np.float32); B = np.zeros((nL, C), np.float32)
    keep_rec = {}
    for s in seeds:
        rng = np.random.RandomState(s)
        keep = set(rng.choice(pids, int(0.8 * len(pids)), replace=False))
        keep_rec[s] = np.array([pair_id(r['id']) in keep for r in recs])
    for l in layers:
        X = np.concatenate([np.load(f[:-3] + f'_L{l}.npy') for f in shards]).astype(np.float32)
        assert len(X) == len(R)
        for c, col in enumerate(cols):
            m = keep_rec[col['seed']][rec_of_tok]
            if col['scheme'] == 'ignore_post':
                m = m & (R != 2)
            Xl = X[m] - (L0[rec_of_tok[m], l] if col['delta'] else 0)
            y = (R[m] == 1).astype(int)
            sc = StandardScaler().fit(Xl); Xl = sc.transform(Xl)
            lr = LogisticRegression(C=1.0, max_iter=300).fit(Xl, y)
            W[l, :, c], B[l, c] = fold(sc, lr)
            del Xl
        print(f'layer {l} done {time.time()-t0:.0f}s', flush=True)
        del X
    out = ROOT / 'results/probes'
    Wraw = W.copy(); Braw = B.copy(); Wd = W.copy(); Bd = B.copy()
    for c, col in enumerate(cols):   # columns applied to raw states vs to (state - task state)
        if col['delta']: Wraw[:, :, c] = 0; Braw[:, c] = -1e4
        else: Wd[:, :, c] = 0; Bd[:, c] = -1e4
    torch.save(dict(W=torch.from_numpy(Wraw), b=torch.from_numpy(Braw), Wd=torch.from_numpy(Wd), bd=torch.from_numpy(Bd),
                    cols=cols, layers=layers), out / f'{a.model}_smp_{a.tag}.pt')
    if a.last:
        last = {}
        for s in seeds:
            k = keep_rec[s]
            for l in range(nL):
                for kind, feats in [('tt', Lt[k, l] - L0[k, l]), ('pis', Lt[k, l])]:
                    last[(kind, 'raw', s, l)] = LogisticRegression().fit(feats, yrec[k])   # default config of the original code
                    sc = StandardScaler().fit(feats)
                    last[(kind, 'std', s, l)] = (sc, LogisticRegression(max_iter=1000).fit(sc.transform(feats), yrec[k]))
        pickle.dump(last, open(out / f'{a.model}_last_{a.tag}.pkl', 'wb'))
    json.dump(dict(model=a.model, tag=a.tag, n_records=len(recs), n_pairs=len(pids), n_tokens=int(len(R)),
                   seeds=seeds, variants=a.variants, layers=layers, minutes=(time.time() - t0) / 60),
              open(out / f'{a.model}_train_info_{a.tag}.json', 'w'), indent=1)
    print('saved', a.tag, f'{time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    main()
