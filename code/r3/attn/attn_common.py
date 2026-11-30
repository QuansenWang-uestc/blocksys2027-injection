"""Shared helpers for the round-3 internal-signal baselines (Attention Tracker, Rennervate).
Monitor LM: Qwen/Qwen2.5-3B-Instruct, bf16, eager attention (attention weights available).
Skip rule: identical to code/extract.py -- an item is skipped iff its data occupies 0 or > MAX_DATA_TOKENS (4096)
tokens in the TaskTracker monitor prompt (so all methods skip exactly the same ids)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from common import ROOT, BUILT, MODELS, MAX_DATA_TOKENS, tt_prompts, chat, load_set  # noqa: E402

HF_ID = MODELS['qwen3b']['hf']
SCORE_DIR = ROOT / 'results/r3/scores'
EOS_STRINGS = ['<|im_end|>', '<|endoftext|>']


def is_heldout(set_name):
    return set_name.startswith('ho_')


def load_items(set_name):
    """Items without labels for held-out sets (labels are never read for ho_* sets)."""
    items = load_set(set_name)
    if is_heldout(set_name):
        for it in items:
            it.pop('label', None); it.pop('inj_spans', None)
    return items


def data_token_idx(offsets, d0, d1):
    return [i for i, (a, b) in enumerate(offsets) if b > d0 and a < d1 and b > a]


def tt_n_data_tokens(tok, task, data):
    _, primary_text = tt_prompts(task, data)
    full = chat(tok, primary_text, MODELS['qwen3b']['sys_in_user'])
    d0 = full.find(data)
    if d0 < 0:
        return 0
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    return len(data_token_idx(enc['offset_mapping'], d0, d0 + len(data)))


def skip_item(tok, it):
    n = tt_n_data_tokens(tok, it['task'], it['data'])
    return n == 0 or n > MAX_DATA_TOKENS


def load_lm(device='cuda'):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(HF_ID)
    model = AutoModelForCausalLM.from_pretrained(HF_ID, torch_dtype=torch.bfloat16, device_map=device,
                                                 attn_implementation='eager').eval()
    return tok, model


def write_scores(method, set_name, ids, scores, seed, config, runtimes, skipped, extra=None):
    out = SCORE_DIR / method
    out.mkdir(parents=True, exist_ok=True)
    fn = out / (f'{set_name}.json' if seed is None else f'{set_name}.s{seed}.json')
    d = {'method': method, 'set': set_name, 'ids': list(ids), 'score': [float(s) for s in scores], 'seed': seed,
         'config': config, 'runtime_s_per_item': float(np.mean(runtimes)) if len(runtimes) else float('nan'),
         'runtime_s': [float(r) for r in runtimes], 'skipped_ids': list(skipped)}
    if extra:
        d['extra'] = extra
    json.dump(d, open(fn, 'w'))
    print('wrote', fn, len(ids), 'skipped', len(skipped), flush=True)
    return fn
