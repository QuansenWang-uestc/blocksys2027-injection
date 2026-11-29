"""Sanity check (training distribution only): token-level AUC of the seed-0 exploration probes on the
20% of training pairs that seed 0 did not use."""
import sys, os, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.metrics import roc_auc_score
from train_probes import train_dir, pair_id
d = train_dir('qwen3b'); shards = [s for s in sorted(glob.glob(d + '/shard_*.pt')) if '_L' not in os.path.basename(s)]
recs = []
for f in shards: recs += [r for r in torch.load(f) if not r.get('skipped')]
pids = sorted(set(pair_id(r['id']) for r in recs)); rng = np.random.RandomState(0)
keep = set(rng.choice(pids, int(0.8 * len(pids)), replace=False))
R = np.concatenate([r['tok_roles'].numpy() for r in recs]); rec_of = np.concatenate([np.full(len(r['tok_roles']), i) for i, r in enumerate(recs)])
held = np.array([pair_id(r['id']) not in keep for r in recs])[rec_of] & (R != 2)
P = torch.load('results/probes/qwen3b_smp_explore.pt')
for l in range(P['W'].shape[0]):
    X = np.concatenate([np.load(f[:-3] + f'_L{l}.npy') for f in shards]).astype(np.float32)[held]
    z = X @ P['W'][l, :, 0].numpy() + P['b'][l, 0].numpy()
    print('layer', l, 'heldout token AUC %.4f' % roc_auc_score(R[held] == 1, z), flush=True)
