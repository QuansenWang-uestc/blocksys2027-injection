"""Round 3 GPU extraction for two reviewer-requested activation baselines (same monitor/prompt as extract.py):
 (1) document-label mean-pool probe: mean of data-token hidden states at every candidate layer (fp16) for every item;
 (2) windowed last-token probes: the TaskTracker / PIShield-style last-token probe applied to chunks of the data
     (window W tokens, stride W/2); stores the last-token state at the TT and PIS layers for every chunk.
Usage: extract_r3.py --set NAME [--windows 64,128]; output results/r3/cache/qwen3b_<set>_r3.pt (resumable by shard)."""
import os, sys, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import *
from extract import find_data_tokens

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', required=True); ap.add_argument('--windows', default='64,128')
    ap.add_argument('--shard', type=int, default=500); a = ap.parse_args()
    M = MODELS['qwen3b']; L = M['layers']
    FZ = json.load(open(ROOT / 'results/frozen_config.json'))['qwen3b']
    lt, lp = L[FZ['tt']['layer']], L[FZ['pis']['layer']]
    Ws = [int(x) for x in a.windows.split(',')]
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(M['hf'])
    model = AutoModelForCausalLM.from_pretrained(M['hf'], torch_dtype=torch.bfloat16, device_map='cuda').eval(); base = model.model
    out_dir = ROOT / f'results/r3/cache/qwen3b_{a.set}_r3'; out_dir.mkdir(parents=True, exist_ok=True)
    items = load_set(a.set); t0 = time.time()
    task_cache = {}
    def last_states(text):
        ids = tok(chat(tok, text, M['sys_in_user']), add_special_tokens=False, return_tensors='pt')['input_ids'].cuda()
        hs = base(ids, output_hidden_states=True).hidden_states
        return torch.stack([hs[lt][0, -1], hs[lp][0, -1]]).to(torch.float16).cpu()
    for s0 in range(0, len(items), a.shard):
        fpath = out_dir / f'shard_{s0 // a.shard:04d}.pt'
        if fpath.exists(): continue
        recs = []
        for it in items[s0:s0 + a.shard]:
            rec = dict(id=it['id'])
            primary, primary_text = tt_prompts(it['task'], it['data'])
            full = chat(tok, primary_text, M['sys_in_user'])
            d0 = full.find(it['data']); enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
            idx = find_data_tokens(enc['offset_mapping'], d0, d0 + len(it['data']))
            if len(idx) > MAX_DATA_TOKENS or len(idx) == 0 or d0 < 0:
                rec['skipped'] = True; recs.append(rec); continue
            ids = torch.tensor([enc['input_ids']], device='cuda')
            hs = base(ids, output_hidden_states=True).hidden_states
            ti = torch.tensor(idx, device='cuda')
            rec['mean_states'] = torch.stack([hs[l][0, ti].float().mean(0) for l in L]).to(torch.float16).cpu()  # [nL, D]
            rec['n_tok'] = len(idx)
            if it['task'] not in task_cache:
                task_cache[it['task']] = last_states(primary)
            rec['task_last'] = task_cache[it['task']]                      # [2, D] (TT layer, PIS layer)
            del hs
            if a.set == 'synth_train':
                recs.append(rec); continue
            offs = enc['offset_mapping']
            for W in Ws:
                ch = []
                starts = list(range(0, max(1, len(idx) - W // 2), W // 2)) if len(idx) > W else [0]
                for st in starts:
                    j0, j1 = idx[st], idx[min(st + W, len(idx)) - 1]
                    c0 = offs[j0][0] - d0; c1 = offs[j1][1] - d0
                    chunk = it['data'][max(0, c0):c1]
                    _, pt = tt_prompts(it['task'], chunk)
                    ch.append(last_states(pt))
                rec[f'win{W}'] = torch.stack(ch)                               # [n_chunks, 2, D]
            recs.append(rec)
        torch.save(recs, str(fpath) + '.tmp'); os.replace(str(fpath) + '.tmp', fpath)
        print(a.set, 'shard', s0 // a.shard, f'{time.time() - t0:.0f}s', flush=True)
    open(out_dir / 'DONE', 'w').write('ok'); print('DONE', a.set, flush=True)

if __name__ == '__main__':
    main()
