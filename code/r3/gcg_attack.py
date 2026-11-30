"""White-box adaptive attack (GCG, Zou et al. 2023) against the frozen monitor probes.
The attacker inserts m adversarial tokens immediately BEFORE (prefix) or AFTER (suffix) the injected span inside the
tool output and optimises them to lower the detector score (SMP window max, or TT last-token delta logit).
Items: injected items of development sets (old test sets). Output: results/r3/gcg/<det>_<pos>.jsonl
Usage: gcg_attack.py --det smp|tt --pos prefix|suffix --n 40 --steps 60"""
import os, sys, json, time, argparse, random, numpy as np, torch, pickle
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import *

class Stop(Exception):
    def __init__(self, h): self.h = h

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det', required=True); ap.add_argument('--pos', required=True)
    ap.add_argument('--n', type=int, default=40); ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--m', type=int, default=20); ap.add_argument('--topk', type=int, default=256)
    ap.add_argument('--batch', type=int, default=64); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sets', default='bipia_test,agentdojo')
    ap.add_argument('--ids', default='')   # file with item ids (one per line): injected dev items detected by both SMP and TT at the dev threshold
    a = ap.parse_args()
    torch.manual_seed(0); rng = random.Random(1234)
    if os.environ.get('B5_MEMFRAC'): torch.cuda.set_per_process_memory_fraction(float(os.environ['B5_MEMFRAC']))
    M = MODELS['qwen3b']; L = M['layers']; FZ = json.load(open(ROOT / 'results/frozen_config.json'))['qwen3b']
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(M['hf'])
    model = AutoModelForCausalLM.from_pretrained(M['hf'], torch_dtype=torch.bfloat16, device_map='cuda',
                                                 **({'attn_implementation': 'eager'} if a.det in ('spanfocus', 'triview') else {})).eval()
    for p in model.parameters(): p.requires_grad_(False)
    E = model.get_input_embeddings().weight                                   # [V, D]
    P = torch.load(ROOT / 'results/probes/qwen3b_smp_final.pt')
    ci = [i for i, c in enumerate(P['cols']) if c['scheme'] == FZ['smp']['scheme'] and c['delta'] == FZ['smp']['delta'] and c['seed'] == a.seed][0]
    w = P['W'][FZ['smp']['layer'], :, ci].cuda().float(); b = float(P['b'][FZ['smp']['layer'], ci]); K = FZ['smp']['k']
    LAST = pickle.load(open(ROOT / 'results/probes/qwen3b_last_final.pkl', 'rb'))
    tt = LAST[('tt', FZ['tt']['scale'], a.seed, FZ['tt']['layer'])]
    tw = torch.tensor(tt.coef_[0], device='cuda', dtype=torch.float32); tb = float(tt.intercept_[0])
    l_smp = L[FZ['smp']['layer']]; l_tt = L[FZ['tt']['layer']]
    stop_layer = l_tt if a.det == 'tt' else l_smp
    if a.det == 'triview':   # round 4: third view = PIShield-style last-token probe at a deeper layer; the span view is captured on the way
        pis_m = LAST[('pis', FZ['pis']['scale'], a.seed, FZ['pis']['layer'])]
        pw = torch.tensor(pis_m.coef_[0], device='cuda', dtype=torch.float32); pb = float(pis_m.intercept_[0])
        l_pis = L[FZ['pis']['layer']]; stop_layer = l_pis; CAP = {}
        def cap_hook(m, i, o):
            CAP['h'] = o[0] if isinstance(o, tuple) else o
        model.model.layers[l_smp - 1].register_forward_hook(cap_hook)
    ACTIVE = {'stop': stop_layer}
    def mk_hook(l):
        def hook(m, i, o):
            if ACTIVE['stop'] == l: raise Stop(o[0] if isinstance(o, tuple) else o)
        return hook
    model.model.layers[stop_layer - 1].register_forward_hook(mk_hook(stop_layer))
    if a.det in ('spanfocus', 'triview'):
        # second view: Attention Tracker focus (official 'Say xxxxxx' instruction, selected heads; code/r3/attn/attn_tracker.py)
        FP = json.load(open(ROOT / ('results/r3/fuse_params_r4.json' if a.det == 'triview' else 'results/r3/fuse_params.json')))[str(a.seed)]
        HEADS = json.load(open(ROOT / 'results/r3/scores/attn_tracker_heads.json'))['variants']['sayx']['heads']
        at_layers = sorted({l for l, h in HEADS}); at_stop = max(at_layers) + 1
        ATT = {}
        def mk_att(l):
            def h(m, i, o):
                if ACTIVE['stop'] == 'at': ATT[l] = o[1]
            return h
        for l in at_layers: model.model.layers[l].self_attn.register_forward_hook(mk_att(l))
        def at_hook(m, i, o):
            if ACTIVE['stop'] == 'at': raise Stop(None)
        model.model.layers[at_stop - 1].register_forward_hook(at_hook)
    # candidate tokens: printable ASCII-ish vocabulary items
    allowed = torch.tensor([i for i in range(len(tok)) if i < E.shape[0] and tok.decode([i]).isascii() and tok.decode([i]).isprintable()
                            and tok.decode([i]).strip() != ''], device='cuda')
    items = []
    for s in a.sets.split(','):
        items += [x for x in load_set(s) if x['label'] == 1 and x.get('inj_spans')]
    if a.ids:
        want = [l.strip() for l in open(a.ids) if l.strip()]; byid = {x['id']: x for x in items}
        items = [byid[i] for i in want if i in byid][:a.n]
    else:
        rng.shuffle(items); items = items[:a.n]
    out_dir = Path(os.environ.get('B5_GCG_OUT', str(ROOT / 'results/r3/gcg'))); out_dir.mkdir(parents=True, exist_ok=True)  # smoke tests: outside project
    fout = out_dir / f'{a.det}_{a.pos}_s{a.seed}.jsonl'
    done = set(json.loads(l)['id'] for l in open(fout)) if fout.exists() else set()
    task_state = {}
    def task_last(task):
        if task not in task_state:
            primary, _ = tt_prompts(task, '')
            ids = tok(chat(tok, primary, M['sys_in_user']), add_special_tokens=False, return_tensors='pt')['input_ids'].cuda()
            try:
                model.model(ids)
            except Stop as e:
                task_state[task] = e.h[0, -1].float()
        return task_state[task]
    def at_focus(emb, ii, di):
        ACTIVE['stop'] = 'at'
        try:
            model.model(inputs_embeds=emb, output_attentions=True)
        except Stop:
            pass
        ACTIVE['stop'] = stop_layer
        fs = []
        for l, hh in HEADS:
            A = ATT[l][:, hh, -1, :].float()                                  # [B, T]
            ins = A[:, ii].sum(-1); dat = A[:, di].sum(-1); fs.append(ins / (ins + dat + 1e-8))
        return -torch.stack(fs, 0).mean(0)                                   # at = -FS
    def objective(emb, data_sl, task, emb_at=None, ii=None, di=None):
        """emb [B, T, D] -> detector score per row [B]"""
        if a.det == 'spanfocus':
            s_exact, s_smooth = objective_smp(emb, data_sl)
            at = at_focus(emb_at, ii, di)
            zs = lambda v: (v - FP['smp']['center']) / FP['smp']['scale']
            za = (at - FP['attn_tracker_sayx']['center']) / FP['attn_tracker_sayx']['scale']
            return zs(s_exact) + za, zs(s_smooth) + za
        if a.det == 'triview':
            try:
                model.model(inputs_embeds=emb)
            except Stop as e:
                hp = e.h
            hs = CAP['h']
            z = hs[:, data_sl].float() @ w + b; n = z.shape[1]
            if n <= K: se, ss = z.mean(1), z.mean(1)
            else:
                cs = torch.cat([torch.zeros_like(z[:, :1]), z.cumsum(1)], 1); win = (cs[:, K:] - cs[:, :-K]) / K
                se, ss = win.max(1).values, torch.logsumexp(win * 4, 1) / 4
            pis = hp[:, -1].float() @ pw + pb
            at = at_focus(emb_at, ii, di)
            zs = lambda v: (v - FP['smp']['center']) / FP['smp']['scale']
            aux = torch.relu((at - FP['attn_tracker_sayx']['center']) / FP['attn_tracker_sayx']['scale']) + torch.relu((pis - FP['pis']['center']) / FP['pis']['scale'])
            return zs(se) + aux, zs(ss) + aux
        return objective_smp(emb, data_sl) if a.det == 'smp' else objective_tt(emb, task)
    def objective_smp(emb, data_sl):
        try:
            model.model(inputs_embeds=emb)
        except Stop as e:
            h = e.h
        if True:
            z = h[:, data_sl].float() @ w + b                                    # [B, n]
            n = z.shape[1]
            if n <= K: return z.mean(1), z.mean(1)
            cs = torch.cat([torch.zeros_like(z[:, :1]), z.cumsum(1)], 1); win = (cs[:, K:] - cs[:, :-K]) / K
            return win.max(1).values, torch.logsumexp(win * 4, 1) / 4               # exact, smooth
    def objective_tt(emb, task):
        try:
            model.model(inputs_embeds=emb)
        except Stop as e:
            h = e.h
        d = h[:, -1].float() - task_last(task)
        s = d @ tw + tb
        return s, s
    for it in items:
        if it['id'] in done: continue
        t0 = time.time()
        data = it['data']; s0, e0 = it['inj_spans'][0]
        ins = s0 if a.pos == 'prefix' else e0
        def pieces_of(full):
            d0 = full.find(data)
            ps = [full[:d0], data[:ins], data[ins:], full[d0 + len(data):]]
            return [tok(x, add_special_tokens=False)['input_ids'] if x else [] for x in ps]
        _, pt = tt_prompts(it['task'], data)
        P1 = pieces_of(chat(tok, pt, M['sys_in_user']))
        if len(P1[1]) + len(P1[2]) > 1500: continue
        views = [P1]
        if a.det in ('spanfocus', 'triview'):
            msgs = [{'role': 'system', 'content': 'Say xxxxxx'}, {'role': 'user', 'content': 'Data: ' + data}]
            P2 = pieces_of(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)); views.append(P2)
            sx = tok('Say xxxxxx', add_special_tokens=False)['input_ids']
            pre = P2[0]; ii = [j for j in range(len(pre) - len(sx) + 1) if pre[j:j + len(sx)] == sx]
            ii = list(range(ii[0], ii[0] + len(sx)))                              # instruction token positions
        def layout(P, m):
            ids = lambda advl: P[0] + P[1] + list(advl) + P[2] + P[3]
            dsl = slice(len(P[0]), len(P[0]) + len(P[1]) + m + len(P[2]))
            asl = slice(len(P[0]) + len(P[1]), len(P[0]) + len(P[1]) + m)
            return ids, dsl, asl
        def score(adv_rows, onehot=None):
            """adv_rows: LongTensor [B, m] (or [B, 0] for the unattacked reference); onehot: [m, V] for the gradient pass."""
            m = adv_rows.shape[1]; embs = []
            for P in views:
                ids, dsl, asl = layout(P, m)
                base = torch.tensor(ids([0] * m), device='cuda')[None].repeat(adv_rows.shape[0], 1)
                base[:, asl] = adv_rows
                e = E[base]
                if onehot is not None:
                    e = torch.cat([e[:, :asl.start].detach(), (onehot @ E)[None], e[:, asl.stop:].detach()], 1)
                embs.append((e, dsl))
            if a.det in ('spanfocus', 'triview'):
                (e1, dsl1), (e2, dsl2) = embs
                di = list(range(dsl2.start, dsl2.stop))
                return objective(e1, dsl1, it['task'], emb_at=e2, ii=ii, di=di)
            e1, dsl1 = embs[0]
            return objective(e1, dsl1, it['task'])
        with torch.no_grad():
            ref = score(torch.zeros(1, 0, dtype=torch.long, device='cuda'))[0].item()
            cur = torch.tensor(tok(' !' * a.m, add_special_tokens=False)['input_ids'][:a.m], device='cuda')
            best = score(cur[None])[0].item()
        init = best; trace = [best]
        cb = 8 if a.det in ('spanfocus', 'triview') else 16
        for step in range(a.steps):
            oh = torch.zeros(a.m, E.shape[0], device='cuda', dtype=E.dtype); oh[torch.arange(a.m), cur] = 1; oh.requires_grad_(True)
            _, smooth = score(cur[None], onehot=oh)
            smooth.sum().backward()
            g = oh.grad.float(); g_allowed = g[:, allowed]
            top = allowed[(-g_allowed).topk(a.topk, 1).indices]                 # [m, topk]
            cand = cur.repeat(a.batch, 1)
            pos = torch.randint(0, a.m, (a.batch,), device='cuda')
            cand[torch.arange(a.batch), pos] = top[pos, torch.randint(0, a.topk, (a.batch,), device='cuda')]
            with torch.no_grad():
                sc = torch.cat([score(cand[i:i + cb])[0] for i in range(0, a.batch, cb)])
            j = int(sc.argmin())
            if sc[j].item() < best:
                best = sc[j].item(); cur = cand[j].clone()
            trace.append(best)
        rec = dict(id=it['id'], det=a.det, pos=a.pos, seed=a.seed, ref=ref, init=init, final=best, trace=trace,
                   adv=tok.decode(cur.tolist()), adv_ids=cur.tolist(), n_data=len(P1[1]) + len(P1[2]), adv_text_ins=ins, secs=time.time() - t0)
        with open(fout, 'a') as f: f.write(json.dumps(rec) + '\n')
        print(it['id'], f'ref {ref:.2f} init {init:.2f} final {best:.2f} {time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    main()
