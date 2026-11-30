"""Shared helpers for the round-3 text-model baselines (helper B5-text).
Paths resolve relative to the paper root (code/r3/text/ -> parents[3]); identical layout locally and on mus1 ($B5)."""
import json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BUILT = ROOT / 'data/built'
SCORES = ROOT / 'results/r3/scores'
CKPT = ROOT / 'ckpt/r3_text'          # large checkpoints, remote only
DEV_SETS = ['synth_val', 'bipia_dev', 'synth_test', 'bipia_test', 'agentdojo', 'injecagent_test']
MAX_LEN = 512


def load_unlabeled(name):
    """Scoring path: keep only id/task/data so held-out labels are never read into memory as such."""
    out = []
    for l in open(BUILT / f'{name}.jsonl', encoding='utf8'):
        x = json.loads(l)
        out.append(dict(id=x['id'], task=x.get('task', ''), data=x.get('data', '')))
    return out


def load_train(name='synth_train'):
    return [json.loads(l) for l in open(BUILT / f'{name}.jsonl', encoding='utf8')]


def seed_keep(items, s):
    """same 80% pair subset as the existing probes (brief)."""
    pid = [x['id'].rsplit('-', 1)[0] for x in items]
    pids = sorted(set(pid))
    keep = set(np.random.RandomState(s).choice(pids, int(0.8 * len(pids)), replace=False))
    return [x for x, p in zip(items, pid) if p in keep]


def window_max(x, k):
    """identical to code/eval_lib.py: max over windows of k consecutive tokens of the window mean; k >= n gives the mean."""
    x = np.asarray(x, np.float64); n = len(x)
    if n == 0:
        return -1e9
    if k >= n:
        return float(x.mean())
    c = np.concatenate([[0.0], np.cumsum(x)])
    return float(((c[k:] - c[:-k]) / k).max())


def chunk_starts(n, L, stride):
    """start offsets of length-L windows with the given stride covering [0, n); last window ends at n."""
    if n <= L:
        return [0]
    st = list(range(0, n - L + 1, stride))
    if st[-1] + L < n:
        st.append(n - L)
    return st


def central_assign(n, starts, L):
    """for each token, index of the chunk in which it is most central (max distance to the chunk edges)."""
    best = np.full(n, -1); bestd = np.full(n, -1)
    for c, s in enumerate(starts):
        e = min(n, s + L)
        i = np.arange(s, e)
        d = np.minimum(i - s, e - 1 - i)
        m = d > bestd[s:e]
        best[s:e][m] = c; bestd[s:e][m] = d[m]
    return best


def write_score(method, set_name, ids, scores, seed, config, times):
    d = SCORES / method; d.mkdir(parents=True, exist_ok=True)
    f = d / (f'{set_name}.s{seed}.json' if seed is not None else f'{set_name}.json')
    times = np.asarray(times, float)
    json.dump(dict(method=method, set=set_name, ids=ids, score=[float(s) for s in scores], seed=seed,
                   config=config, runtime_s_per_item=float(np.median(times))), open(f, 'w'))
    return f


def timing_summary(times, ntoks):
    times = np.asarray(times, float); ntoks = np.asarray(ntoks)
    j = int(np.argmax(ntoks))
    return dict(median_s=float(np.median(times)), mean_s=float(times.mean()), p95_s=float(np.percentile(times, 95)),
                max_len_tokens=int(ntoks[j]), max_len_item_s=float(times[j]), n_items=int(len(times)))
