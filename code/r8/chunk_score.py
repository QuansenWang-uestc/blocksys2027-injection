"""Round 8: chunked TwinTrace scores (GPU, local RTX 5090, <=10 GiB). For every item whose data occupy more than W tokens in the
TaskTracker monitor prompt (same tokenisation and chunking rule as code/r3/extract_r3.py: windows of W data tokens, stride W/2),
each chunk is scored as an ordinary input: Attention Tracker 'sayx' focus score (same heads, prompt and normalize_sum as
code/r3/attn/attn_tracker.py) and the PIShield-style last-token probe (layer 32, 5 seeds, frozen probes). Items with <= W data
tokens are not recomputed (their single chunk is the whole input). Labels are never read.
Output results/r8/chunk/<set>.pkl = {W: {id: {'at': [...], 'pis': {seed: [...]}}}} (resumable per (set, W)).
Sanity: --check N recomputes N short items as one chunk and compares with the stored single-pass scores."""
import os, sys, json, time, pickle, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'r3', 'attn'))
from common import *
from attn_tracker import head_map, SAYX, HEADS_FILE
from attn_common import load_lm, data_token_idx
torch.cuda.set_per_process_memory_fraction(0.30)
ap = argparse.ArgumentParser(); ap.add_argument('--sets', nargs='+', required=True); ap.add_argument('--W', nargs='+', type=int, default=[512, 256])
ap.add_argument('--check', type=int, default=0); a = ap.parse_args()
OUT = ROOT / 'results/r8/chunk'; OUT.mkdir(parents=True, exist_ok=True)
FZ = json.load(open(ROOT / 'results/frozen_config.json'))['qwen3b']; LP = MODELS['qwen3b']['layers'][FZ['pis']['layer']]
LAST = pickle.load(open(ROOT / 'results/probes/qwen3b_last_final.pkl', 'rb')); PROBE = {sd: LAST[('pis', FZ['pis']['scale'], sd, FZ['pis']['layer'])] for sd in range(5)}
HEADS = json.load(open(HEADS_FILE))['variants']['sayx']['heads']
tok, model = load_lm(); base = model.model
@torch.no_grad()
def score_chunk(task, chunk):
    hm = head_map(tok, model, SAYX, chunk); at = -float(np.mean([hm[l, h] for l, h in HEADS]))
    _, pt = tt_prompts(task, chunk); model.set_attn_implementation('sdpa')
    ids = tok(chat(tok, pt, MODELS['qwen3b']['sys_in_user']), add_special_tokens=False, return_tensors='pt')['input_ids'].cuda()
    h = base(ids, output_hidden_states=True).hidden_states[LP][0, -1].to(torch.float16).float().cpu().numpy()[None]
    model.set_attn_implementation('eager')
    return at, {sd: float(PROBE[sd].decision_function(h)[0]) for sd in range(5)}
def chunks(it, W):
    _, primary_text = tt_prompts(it['task'], it['data'])
    full = chat(tok, primary_text, MODELS['qwen3b']['sys_in_user']); d0 = full.find(it['data'])
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True); offs = enc['offset_mapping']
    idx = data_token_idx(offs, d0, d0 + len(it['data']))
    if d0 < 0 or len(idx) == 0 or len(idx) > MAX_DATA_TOKENS or len(idx) <= W: return None
    out = []
    for st in range(0, max(1, len(idx) - W // 2), W // 2):
        j0, j1 = idx[st], idx[min(st + W, len(idx)) - 1]; out.append(it['data'][max(0, offs[j0][0] - d0):offs[j1][1] - d0])
    return out
if a.check:
    import glob
    s = a.sets[0]; items = load_set(s)[:a.check]
    at_ref = dict(zip(*[json.load(open(ROOT / f'results/r3/scores/attn_tracker_sayx/{s}.json'))[k] for k in ('ids', 'score')]))
    d = pickle.load(open(ROOT / f'results/r3/allscores/{s}.pkl', 'rb')); pis_ref = dict(zip(d['ids'], d['scores'][('pis', 0)]))
    for it in items:
        at, p = score_chunk(it['task'], it['data']); print(it['id'], round(at, 5), round(at_ref.get(it['id'], np.nan), 5), round(p[0], 4), round(float(pis_ref.get(it['id'], np.nan)), 4))
    sys.exit()
for s in [x for x in a.sets if x != "none"]:
    f = OUT / f'{s}.pkl'; res = pickle.load(open(f, 'rb')) if f.exists() else {}
    items = load_set(s)
    for W in a.W:
        if W in res: continue
        t0 = time.time(); R = {}; nch = 0
        for it in items:
            cs = chunks(it, W)
            if cs is None: continue
            at, ps = [], {sd: [] for sd in range(5)}
            for c in cs:
                x, p = score_chunk(it['task'], c); at.append(x)
                for sd in range(5): ps[sd].append(p[sd])
            R[it['id']] = dict(at=at, pis=ps); nch += len(cs)
        res[W] = R; pickle.dump(res, open(str(f) + '.tmp', 'wb')); os.replace(str(f) + '.tmp', f)
        print(s, 'W', W, 'items', len(R), 'chunks', nch, f'{time.time() - t0:.0f}s', time.strftime('%T'), flush=True)
print('CHUNK_DONE', a.sets, time.strftime('%F %T'), flush=True)
