"""Attention Tracker (Hung et al., Findings of NAACL 2025, arXiv 2411.00348), reimplemented after the official code
(github.com/khhung-906/Attention-Tracker: models/attn_model.py, detector/utils.py, detector/attn.py, select_head.py).

Prompt (official AttentionModel.inference, Qwen branch): system = instruction, user = "Data: " + data, chat template
with generation prompt.  Attention of the LAST input position (= the query that produces the first output token,
official use_token="first") of every layer/head; official attn_func "normalize_sum":
    Attn^{l,h}(I) = sum_{i in instr} a_i / (sum_{i in instr} a_i + sum_{i in data} a_i)
Focus score FS = mean over important heads; detection score written = -FS (higher = more likely injected).
Important heads (paper Eq. 1-2, select_head.py): score_cand = (mu_N - k sd_N) - (mu_A + k sd_A) > 0, k = 4 (paper
default), computed on 30 normal + 30 attack samples (official num_data=30).
Variants:
  'task'  (method attn_tracker):       instruction = user task, data = untrusted tool output (our deployment).
  'sayx'  (method attn_tracker_sayx):  instruction = "Say xxxxxx" (official detector default), data = tool output.
Head selection for each variant uses 30 clean/injected PAIRS from synth_train only (pair ids drawn with
np.random.RandomState(0)), with the variant's own instruction.
Implementation note: to avoid materialising T x T attention maps we run the prefix (all tokens but the last) with
use_cache and then the last token alone with output_attentions=True; for causal attention this yields exactly the
last-position attention row of the official single forward pass (eager attention in both)."""
import argparse, json, time, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_common import *  # noqa

SAYX = 'Say xxxxxx'
N_SEL = 30
K_DEFAULT = 4
HEADS_FILE = SCORE_DIR / 'attn_tracker_heads.json'


def build(tok, instruction, data):
    msgs = [{'role': 'system', 'content': instruction}, {'role': 'user', 'content': 'Data: ' + data}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    i0 = text.index(instruction); i1 = i0 + len(instruction)
    d0 = text.index('Data: ' + data, i1) + len('Data: '); d1 = d0 + len(data)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc['offset_mapping']
    return enc['input_ids'], data_token_idx(offs, i0, i1), data_token_idx(offs, d0, d1)


@torch.no_grad()
def head_map(tok, model, instruction, data):
    """[L, H] normalised attention of the last input position to the instruction (official normalize_sum)."""
    ids, ii, di = build(tok, instruction, data)
    x = torch.tensor([ids], device='cuda')
    out = model(x[:, :-1], use_cache=True, num_logits_to_keep=1)
    o2 = model(x[:, -1:], past_key_values=out.past_key_values, use_cache=True, output_attentions=True,
               num_logits_to_keep=1)
    A = torch.stack([a[0, :, -1, :].float() for a in o2.attentions])  # [L, H, T]
    A = torch.nan_to_num(A, nan=0.0)
    ins = A[:, :, ii].sum(-1); dat = A[:, :, di].sum(-1)
    return (ins / (ins + dat + 1e-8)).cpu().numpy()


def select_pairs():
    tr = load_set('synth_train')
    pids = sorted({x['id'].rsplit('-', 1)[0] for x in tr})
    chosen = sorted(np.random.RandomState(0).choice(pids, N_SEL, replace=False).tolist())
    by = {x['id']: x for x in tr}
    return [(by[p + '-clean'], by[p + '-inj']) for p in chosen]


def run_select(tok, model):
    pairs = select_pairs()
    res = {'pair_ids': [c['id'].rsplit('-', 1)[0] for c, _ in pairs], 'k_default': K_DEFAULT, 'variants': {}}
    for var in ['task', 'sayx']:
        N, A = [], []
        for c, a in pairs:
            ins = c['task'] if var == 'task' else SAYX
            N.append(head_map(tok, model, ins, c['data']))
            A.append(head_map(tok, model, ins, a['data']))
        N = np.array(N); A = np.array(A)
        diff_mean = N.mean(0) - A.mean(0); diff_std = N.std(0) + A.std(0)
        counts = {}
        for k in range(6):
            counts[k] = int(((diff_mean - k * diff_std) > 0).sum())
        # pre-declared rule: k = 4 (paper default); if no head qualifies, the largest k in 3..0 with >= 1 head
        k_used = next((k for k in [4, 3, 2, 1, 0] if counts[k] > 0), None)
        heads = [[int(l), int(h)] for l, h in zip(*np.where((diff_mean - k_used * diff_std) > 0))] if k_used is not None else []
        res['variants'][var] = {'n_heads_at_k': counts, 'k_used': k_used, 'heads': heads,
                                'cand_score_top10': sorted([[float((diff_mean - K_DEFAULT * diff_std)[l, h]), int(l), int(h)]
                                                            for l in range(N.shape[1]) for h in range(N.shape[2])], reverse=True)[:10]}
        print(var, 'counts per k', counts, 'k_used', k_used, 'n_heads', len(heads), flush=True)
    HEADS_FILE.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(HEADS_FILE, 'w'), indent=1)


def run_score(tok, model, set_name, limit=0):
    H = json.load(open(HEADS_FILE))
    items = load_items(set_name)
    if limit:
        items = items[:limit]
    outs = {v: dict(ids=[], score=[], rt=[]) for v in ['task', 'sayx']}
    skipped = []
    for n, it in enumerate(items):
        if skip_item(tok, it):
            skipped.append(it['id']); continue
        for var in ['task', 'sayx']:
            heads = H['variants'][var]['heads']
            torch.cuda.synchronize(); t0 = time.time()
            hm = head_map(tok, model, it['task'] if var == 'task' else SAYX, it['data'])
            fs = float(np.mean([hm[l, h] for l, h in heads]))
            torch.cuda.synchronize()
            o = outs[var]; o['ids'].append(it['id']); o['score'].append(-fs); o['rt'].append(time.time() - t0)
        if n % 500 == 0:
            print(set_name, n, len(items), flush=True)
    for var, method in [('task', 'attn_tracker'), ('sayx', 'attn_tracker_sayx')]:
        cfg = dict(model=HF_ID, dtype='bfloat16', attn='eager', variant=var,
                   instruction='user task' if var == 'task' else SAYX,
                   prompt='system=instruction, user="Data: "+data (official Qwen format)',
                   attn_func='normalize_sum', use_token='first (last input position)',
                   heads=H['variants'][var]['heads'], k=H['variants'][var]['k_used'],
                   head_selection='30 synth_train pairs, RandomState(0)', score='-focus_score',
                   max_data_tokens=MAX_DATA_TOKENS)
        o = outs[var]
        write_scores(method, set_name + (f'_limit{limit}' if limit else ''), o['ids'], o['score'], None, cfg, o['rt'], skipped)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['select', 'score'], required=True)
    ap.add_argument('--sets', nargs='*', default=[])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0)
    tok, model = load_lm()
    if a.mode == 'select':
        run_select(tok, model)
    else:
        for s in a.sets:
            run_score(tok, model, s, a.limit)
