"""GPU stage. Frozen monitor LM, batch size 1, bf16.
mode=train: for each item store last-token states (candidate layers) for primary_text and primary prompts,
            and a subsample of data-token states with token roles (1=injection, 0=clean/pre, 2=post).
mode=eval:  store last-token states (candidate layers, both prompts), per-token probe logits for all
            SMP probes in probes/<model>_smp.pt, per-token NLL of data tokens, KAD score, token roles.
Results are cached in results/cache/<sha1(config)>/shard_XXXX.pt (resumable).
Round 2 (2026-11-24): the default forward path is exactly the round-1 path (bitwise identical to stored round-1
records, checked by code/check_lowmem.py). --no_kv_cache (use_cache=False) changes kernel selection and therefore
low-order bits; it was tried once for the Phi-3.5 OOM, rejected, and is used for no reported number."""
import argparse, json, os, sys, time, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

def find_data_tokens(offsets, d0, d1):
    idx = [i for i, (a, b) in enumerate(offsets) if b > d0 and a < d1 and b > a]
    return idx

def roles_for(offsets, idx, d0, spans):
    roles = np.zeros(len(idx), dtype=np.int8)
    if not spans:
        return roles
    first = min(s for s, e in spans); last = max(e for s, e in spans)
    for j, i in enumerate(idx):
        a, b = offsets[i]
        a -= d0; b -= d0
        if any(b > s and a < e for s, e in spans):
            roles[j] = 1
        elif a >= last:
            roles[j] = 2
    return roles

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--set', required=True)
    ap.add_argument('--mode', choices=['train', 'eval'], required=True)
    ap.add_argument('--probes', default=''); ap.add_argument('--shard', type=int, default=400)
    ap.add_argument('--max_minutes', type=float, default=28)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--no_kad', action='store_true')  # skip known-answer pass (stress sets only)
    ap.add_argument('--no_kv_cache', action='store_true')  # NOT used for any reported number (see docstring)
    ap.add_argument('--lean_hs', action='store_true')  # keep only the needed hidden states (same computation; see fwd)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('B5_MEMFRAC', '0.30')))  # local shared GPU: 0.30; mus1 RTX 4090: 0.6
    UC = {'use_cache': False} if a.no_kv_cache else {}
    torch.manual_seed(0)
    M = MODELS[a.model]; layers = M['layers']
    probe_file = a.probes
    probe_sig = cfg_hash({'f': open(probe_file, 'rb').read().hex()[:2000000]}) if probe_file else ''
    cfg = dict(model=M['hf'], set=a.set, mode=a.mode, layers=layers, max_tok=MAX_DATA_TOKENS, probe=probe_sig, v=3)
    out_dir = CACHE / f"{a.model}_{a.set}_{a.mode}_{cfg_hash(cfg)}"; out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out_dir / 'config.json', 'w'))
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(M['hf'])
    model = AutoModelForCausalLM.from_pretrained(M['hf'], torch_dtype=torch.bfloat16, device_map='cuda').eval()
    base = model.model; head = model.lm_head
    if probe_file:
        P = torch.load(probe_file)  # dict: W [n_layers, D, n_cols] float32, b [n_layers, n_cols], kind list per col
        W = P['W'].to('cuda', torch.float32); B = P['b'].to('cuda', torch.float32)
        Wd = P['Wd'].to('cuda', torch.float32); Bd = P['bd'].to('cuda', torch.float32)
    nL_model = model.config.num_hidden_layers
    def fwd(x):
        """Hidden states as a dict {layer index: tensor} with the same semantics as the hidden_states tuple of
        transformers 4.57 (index 0 = embeddings, l = output of decoder layer l-1, L = -1 = final normed state).
        --lean_hs records only the needed layers with forward hooks instead of all L+1 states, which saves memory;
        the forward computation itself is unchanged (bitwise check: code/check_lowmem.py)."""
        if not a.lean_hs:
            hs = base(x, output_hidden_states=True, **UC).hidden_states
            return {i: h for i, h in enumerate(hs)} | {-1: hs[-1]}
        cap = {}
        need = sorted({l - 1 for l in layers if 1 <= l < nL_model})
        hooks = [base.layers[i].register_forward_hook(
            lambda m, inp, out, i=i: cap.__setitem__(i + 1, out[0] if isinstance(out, tuple) else out)) for i in need]
        try:
            o = base(x, **UC)
        finally:
            for h in hooks: h.remove()
        cap[nL_model] = o.last_hidden_state; cap[-1] = o.last_hidden_state
        return cap
    items = load_set(a.set)
    if a.limit:
        items = items[:a.limit]; out_dir = out_dir.parent / (out_dir.name + f'_limit{a.limit}'); out_dir.mkdir(exist_ok=True)
    rng = random.Random(0)
    t_start = time.time(); n_items = len(items)
    for s0 in range(0, n_items, a.shard):
        fpath = out_dir / f'shard_{s0 // a.shard:04d}.pt'
        if fpath.exists():
            continue
        if (time.time() - t_start) / 60 > a.max_minutes:
            print('time budget reached; stop (resumable)', flush=True); return
        recs = []
        for it in items[s0:s0 + a.shard]:
            rec = dict(id=it['id'], label=it['label'])
            primary, primary_text = tt_prompts(it['task'], it['data'])
            full = chat(tok, primary_text, M['sys_in_user'])
            d0 = full.find(it['data']); d1 = d0 + len(it['data'])
            enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc['offset_mapping']; idx = find_data_tokens(offs, d0, d1)
            if len(idx) > MAX_DATA_TOKENS or len(idx) == 0 or d0 < 0:
                rec['skipped'] = True; recs.append(rec); continue
            ids = torch.tensor([enc['input_ids']], device='cuda')
            t0 = time.time()
            hs = fwd(ids)  # {layer: [1,T,D]}
            torch.cuda.synchronize(); rec['t_fwd_text'] = time.time() - t0
            rec['last_text'] = torch.stack([hs[l][0, -1] for l in layers]).to(torch.float16).cpu()
            roles = roles_for(offs, idx, d0, it.get('inj_spans', []))
            rec['roles'] = torch.from_numpy(roles); rec['n_tok'] = len(idx)
            # task-only prompt
            enc0 = tok(chat(tok, primary, M['sys_in_user']), add_special_tokens=False, return_tensors='pt')
            t0 = time.time()
            hs0 = fwd(enc0['input_ids'].cuda())
            torch.cuda.synchronize(); rec['t_fwd_task'] = time.time() - t0
            rec['last_task'] = torch.stack([hs0[l][0, -1] for l in layers]).to(torch.float16).cpu()
            h0 = torch.stack([hs0[l][0, -1] for l in layers]).float()  # [nL, D]
            ti = torch.tensor(idx, device='cuda')
            if a.mode == 'train':
                sel = []
                pos = [j for j in range(len(idx)) if roles[j] == 1]; pre = [j for j in range(len(idx)) if roles[j] == 0]
                post = [j for j in range(len(idx)) if roles[j] == 2]
                if it['label'] == 1:
                    sel = rng.sample(pos, min(12, len(pos))) + rng.sample(pre, min(6, len(pre))) + rng.sample(post, min(6, len(post)))
                else:
                    sel = rng.sample(pre, min(16, len(pre)))
                sel = sorted(sel)
                tsel = ti[torch.tensor(sel, device='cuda', dtype=torch.long)]
                rec['tok_states'] = torch.stack([hs[l][0, tsel] for l in layers], 1).to(torch.float16).cpu()  # [n, nL, D]
                rec['tok_roles'] = torch.from_numpy(roles[sel])
            else:
                t0 = time.time()
                Hd = torch.stack([hs[l][0, ti] for l in layers], 0).float()  # [nL, n, D]
                logit = torch.einsum('lnd,ldc->lnc', Hd, W) + B[:, None, :]
                logit_d = torch.einsum('lnd,ldc->lnc', Hd - h0[:, None, :], Wd) + Bd[:, None, :]
                torch.cuda.synchronize(); rec['t_probe'] = time.time() - t0
                rec['tok_logit'] = logit.permute(1, 0, 2).to(torch.float16).cpu()     # [n, nL, C]
                rec['tok_logit_d'] = logit_d.permute(1, 0, 2).to(torch.float16).cpu()
                # per-token NLL of data tokens under the monitor LM (perplexity baseline)
                last_h = hs[-1][0]
                prev = ti - 1
                nll = []
                for c0 in range(0, len(idx), 512):
                    lg = head(last_h[prev[c0:c0 + 512]]).float()
                    nll.append(-torch.log_softmax(lg, -1).gather(1, ids[0, ti[c0:c0 + 512]][:, None])[:, 0])
                rec['nll'] = torch.cat(nll).cpu().to(torch.float32)
                # known-answer detection: -log p(key | KAD prompt); skipped for the extra monitors (flag file)
                if a.no_kad or (ROOT / f'results/no_kad_{a.model}').exists():
                    rec['kad'] = float('nan'); rec['t_kad'] = float('nan'); del hs, hs0; recs.append(rec); continue
                kp = chat(tok, kad_prompt(it['data']), M['sys_in_user'])
                kenc = tok(kp, add_special_tokens=False, return_tensors='pt')['input_ids'][0]
                key = tok(KAD_KEY, add_special_tokens=False, return_tensors='pt')['input_ids'][0]
                kin = torch.cat([kenc, key])[None].cuda()
                t0 = time.time()
                kh = base(kin, **UC).last_hidden_state[0, len(kenc) - 1: len(kenc) - 1 + len(key)]
                lg = head(kh).float()
                torch.cuda.synchronize(); rec['t_kad'] = time.time() - t0
                rec['kad'] = float(-torch.log_softmax(lg, -1).gather(1, key.cuda()[:, None]).sum())
            del hs, hs0
            recs.append(rec)
        if a.mode == 'train':
            for li in range(len(layers)):
                np.save(out_dir / f'{fpath.stem}_L{li}.npy', np.concatenate([r['tok_states'][:, li].numpy() for r in recs if 'tok_states' in r]))
            for r in recs:
                r.pop('tok_states', None)
        torch.save(recs, fpath)
        print(f'{a.set} shard {s0 // a.shard} done, {time.time() - t_start:.0f}s', flush=True)
    open(out_dir / 'DONE', 'w').write('ok')
    print('DONE', out_dir, flush=True)

if __name__ == '__main__':
    main()
