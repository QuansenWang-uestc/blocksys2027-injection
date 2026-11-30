"""Rennervate stage 1: attention features of synth_train (training) and synth_val (checkpoint selection by
validation loss, as in the official train.py).  Storage: for each item a fixed random subset of up to N_STORE data
tokens (np.random.RandomState(item index)); the official trainer draws n_prompt = 20 random data tokens per instance
and step, we draw these 20 from the stored subset (storing all tokens would need ~40 GB).  Rounds are zero-padded /
trimmed to m = 32 (official trim_pad_response)."""
import argparse, os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_common import *  # noqa
from rn_lib import *  # noqa

N_STORE = 64
FEAT_DIR = ROOT / 'cache_r3/rn_feats'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--shard', type=int, default=500)
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    a = ap.parse_args()
    assert a.set in ('synth_train', 'synth_val')
    out = FEAT_DIR / a.set; out.mkdir(parents=True, exist_ok=True)
    tok, model = load_lm()
    eos = {tok.convert_tokens_to_ids(s) for s in EOS_STRINGS}
    items = load_set(a.set)
    t_start = time.time()
    for s0 in range(0, len(items), a.shard):
        stem = out / f'shard_{s0 // a.shard:03d}'
        if os.path.exists(str(stem) + '_meta.json') or (s0 // a.shard) % a.nparts != a.part:
            continue
        X, Y, I, meta = [], [], [], []
        for k, it in enumerate(items[s0:s0 + a.shard]):
            gi = s0 + k
            if skip_item(tok, it):
                meta.append(dict(id=it['id'], skipped=True)); continue
            t0 = time.time()
            Fe, idx, offs, d0 = attn_features(tok, model, it['task'], it['data'], eos)
            lab = token_labels(offs, idx, d0, it['inj_spans'])
            nR = Fe.shape[0]; nD = len(idx)
            sel = np.sort(np.random.RandomState(gi).choice(nD, min(N_STORE, nD), replace=False))
            f = Fe[:, :, :, torch.tensor(sel, device='cuda')].permute(3, 1, 2, 0)  # [n, L, H, nR]
            if nR < M_RESP:
                f = torch.nn.functional.pad(f, (0, M_RESP - nR))
            X.append(f.to(torch.float16).cpu().numpy()); Y.append(lab[sel]); I.append(np.full(len(sel), gi))
            meta.append(dict(id=it['id'], nR=int(nR), nD=int(nD), n_inj=int(lab.sum()), t=time.time() - t0))
        np.save(str(stem) + '_X.npy', np.concatenate(X)); np.save(str(stem) + '_y.npy', np.concatenate(Y))
        np.save(str(stem) + '_item.npy', np.concatenate(I))
        json.dump(meta, open(str(stem) + '_meta.json', 'w'))
        print(a.set, 'shard', s0 // a.shard, 'done', f'{time.time() - t_start:.0f}s', flush=True)
    n_sh = (len(items) + a.shard - 1) // a.shard
    if all(os.path.exists(str(out / f'shard_{i:03d}') + '_meta.json') for i in range(n_sh)):
        open(out / 'DONE', 'w').write('ok')
