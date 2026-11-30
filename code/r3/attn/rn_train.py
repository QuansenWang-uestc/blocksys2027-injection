"""Rennervate stage 2: train the token-level detector (official train.py / config/train.yaml), one model per seed on
the seed's 80% subset of synth_train pairs (brief).  Official hyper-parameters: batch 16 instances x n_prompt 20
random data tokens, Adam(betas 0.9/0.98, eps 1e-9, wd 0), ScheduledOptim (init lr d_hidden^-0.5, Noam warm-up
20000 steps, x0.3 after steps 20000/30000/36000), grad-clip 1, 60000 steps, validation loss every 3000 steps,
d_hidden 512, dropout 0.2, 2 residual blocks.  Checkpoint = lowest validation loss (synth_val token-level CE)."""
import argparse, os, sys, time, json, glob
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_common import *  # noqa
from rn_lib import *  # noqa

FEAT_DIR = ROOT / 'cache_r3/rn_feats'
CKPT_DIR = ROOT / 'cache_r3/rn_ckpt'
DEV = os.environ.get('RN_DEVICE', 'cuda')
HP = dict(batch_size=16, n_prompt=20, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0, warm_up_step=20000,
          anneal_steps=[20000, 30000, 36000], anneal_rate=0.3, grad_clip=1.0, total_step=60000, val_step=3000,
          d_hidden=512, dropout=0.2, num_blocks=2, m=M_RESP)


class Feats:
    """Memory-mapped shard arrays (shared page cache across the parallel seed processes)."""
    def __init__(self, name):
        fs = sorted(glob.glob(str(FEAT_DIR / name / 'shard_*_X.npy')))
        for f in fs:  # sequential read to warm the page cache (random mmap reads from NFS are slow otherwise)
            with open(f, 'rb') as fh:
                while fh.read(1 << 26):
                    pass
        self.X = [np.load(f, mmap_mode='r') for f in fs]
        self.y = np.concatenate([np.load(f.replace('_X', '_y')) for f in fs])
        self.item = np.concatenate([np.load(f.replace('_X', '_item')) for f in fs])
        self.shard = np.concatenate([np.full(len(x), k) for k, x in enumerate(self.X)])
        self.local = np.concatenate([np.arange(len(x)) for x in self.X])

    def __len__(self):
        return len(self.y)

    def get(self, rows):
        rows = np.asarray(rows); out = np.empty((len(rows),) + self.X[0].shape[1:], np.float16)
        for k in np.unique(self.shard[rows]):
            m = self.shard[rows] == k
            loc = self.local[rows[m]]; o = np.argsort(loc)
            blk = self.X[k][loc[o]]
            tmp = np.empty_like(blk); tmp[o] = blk
            out[m] = tmp
        return out


def lr_at(step):
    lr = min(step ** -0.5, HP['warm_up_step'] ** -1.5 * step)
    for s in HP['anneal_steps']:
        if step > s:
            lr *= HP['anneal_rate']
    return HP['d_hidden'] ** -0.5 * lr


def main(seed, D, items, V):
    Y, I = D.y, D.item
    pids = sorted({x['id'].rsplit('-', 1)[0] for x in items})
    keep = set(np.random.RandomState(seed).choice(pids, int(0.8 * len(pids)), replace=False))
    inst = [gi for gi in np.unique(I) if items[gi]['id'].rsplit('-', 1)[0] in keep]
    rows = {gi: np.where(I == gi)[0] for gi in inst}
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    det = DetectorV2(d_hidden=HP['d_hidden'], dropout=HP['dropout'], num_blocks=HP['num_blocks']).to(DEV)
    opt = torch.optim.Adam(det.parameters(), betas=HP['betas'], eps=HP['eps'], weight_decay=HP['weight_decay'])
    lossf = nn.CrossEntropyLoss()
    log = []; best = (1e9, None, None); step = 1; t0 = time.time()
    order = []
    while step <= HP['total_step']:
        if len(order) < HP['batch_size']:
            order = list(rng.permutation(inst))  # new epoch (drop_last)
        b = [order.pop() for _ in range(HP['batch_size'])]
        sel = np.concatenate([rng.choice(rows[gi], HP['n_prompt'], replace=len(rows[gi]) < HP['n_prompt']) for gi in b])
        xb = torch.from_numpy(D.get(sel)).to(DEV).float(); yb = torch.from_numpy(Y[sel]).to(DEV)
        det.train()
        loss = lossf(det(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(det.parameters(), HP['grad_clip'])
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        opt.step(); opt.zero_grad()
        if step % HP['val_step'] == 0:
            det.eval(); tot = 0.0; n = 0
            with torch.no_grad():
                for c in range(0, len(V), 2048):
                    r = np.arange(c, min(c + 2048, len(V)))
                    xv = torch.from_numpy(V.get(r)).to(DEV).float(); yv = torch.from_numpy(V.y[r]).to(DEV)
                    lo = det(xv); tot += float(nn.functional.cross_entropy(lo, yv, reduction='sum')); n += len(yv)
            vl = tot / n
            log.append(dict(step=step, train_loss=float(loss), val_loss=vl, lr=lr_at(step), t=time.time() - t0))
            print(f'seed {seed} step {step} train {float(loss):.4f} val {vl:.4f} {time.time() - t0:.0f}s', flush=True)
            if vl < best[0]:
                best = (vl, step, {k: v.detach().cpu().clone() for k, v in det.state_dict().items()})
        step += 1
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({'state': best[2], 'best_step': best[1], 'best_val_loss': best[0], 'log': log, 'hp': HP,
                'n_train_instances': len(inst)}, CKPT_DIR / f'rn_s{seed}.pt')
    json.dump({'seed': seed, 'best_step': best[1], 'best_val_loss': best[0], 'log': log, 'hp': HP,
               'n_train_instances': len(inst), 'train_time_s': time.time() - t0},
              open(SCORE_DIR / 'rennervate' / f'train_log.s{seed}.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--smoke', action='store_true')  # code test only: 200 steps, val on train shards, no outputs kept
    a = ap.parse_args()
    (SCORE_DIR / 'rennervate').mkdir(parents=True, exist_ok=True)
    items = load_set('synth_train')
    D = Feats('synth_train')
    if a.smoke:
        HP.update(total_step=200, val_step=100); V = D
        CKPT_DIR = ROOT / 'cache_r3/rn_ckpt_smoke'; SCORE_DIR = ROOT / 'cache_r3/rn_smoke'
        (SCORE_DIR / 'rennervate').mkdir(parents=True, exist_ok=True)
    else:
        V = Feats('synth_val')
    print('train tokens', len(D), 'pos frac', D.y.mean(), 'val tokens', len(V), flush=True)
    for s in a.seeds:
        main(s, D, items, V)
