"""DeBERTa-v3-base token-classification baselines (round 3, helper B5-text).

variant 'tok' : input = [CLS] data_chunk [SEP]
variant 'task': input = [CLS] task [SEP] data_chunk [SEP]  (tokenizer pair layout; task tokens label -100)
Token labels (same as the probe, scheme post0): data token = 1 iff its char span overlaps an inj_spans span, else 0;
zero-width tokens (offset a == b) are ignored (-100) and excluded from aggregation, as find_data_tokens in code/extract.py.
Long data: chunks of L data tokens (L = 512 - specials - task tokens), stride L//2; per token the logit is taken from the
chunk in which it is most central. Document score = window_max over all data tokens of z = logit1 - logit0
(k=8 -> <method>, k=1 -> <method>_k1, k=all -> <method>_mean).

Usage:
  train : python deberta_tok.py train --variant tok --seed 0 [--lr 2e-5 --epochs 2]
  score : python deberta_tok.py score --variant tok --seed 0 --sets synth_val bipia_dev ...  (works for ho_* unchanged;
          the scoring path reads only id/task/data and never computes metrics)
  select: python deberta_tok.py select --variant tok   (seed-0 grid on synth_val + bipia_dev, logged)
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_text import *

BASE_ID = 'microsoft/deberta-v3-base'
_LOCAL = ROOT / 'models/deberta-v3-base'   # direct download of the same hub files (mirror stalled)
BASE = str(_LOCAL) if (_LOCAL / 'pytorch_model.bin').exists() else BASE_ID
TASK_CAP = 256          # task tokens kept: first 128 + last 128 if longer
TOK_CACHE = {}


def get_tok():
    from transformers import AutoTokenizer
    if 'tok' not in TOK_CACHE:
        TOK_CACHE['tok'] = AutoTokenizer.from_pretrained(BASE)
        assert TOK_CACHE['tok'].is_fast
    return TOK_CACHE['tok']


def encode(tok, task, data, variant, spans=None):
    """returns (prefix ids, data ids, data labels (-100 for zero-width), valid mask, L)."""
    enc = tok(data, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc['input_ids']; offs = enc['offset_mapping']
    valid = np.array([b > a for a, b in offs], bool)
    lab = np.zeros(len(ids), np.int64)
    if spans:
        for j, (a, b) in enumerate(offs):
            if any(b > s and a < e for s, e in spans):
                lab[j] = 1
    lab[~valid] = -100
    if variant == 'task':
        t = tok(task, add_special_tokens=False)['input_ids']
        if len(t) > TASK_CAP:
            t = t[:TASK_CAP // 2] + t[-TASK_CAP // 2:]
        prefix = [tok.cls_token_id] + t + [tok.sep_token_id]
    else:
        prefix = [tok.cls_token_id]
    L = MAX_LEN - len(prefix) - 1
    return prefix, ids, lab, valid, L


def build_train(items, variant):
    tok = get_tok(); ex = []
    for x in items:
        prefix, ids, lab, valid, L = encode(tok, x['task'], x['data'], variant, x.get('inj_spans') or [])
        for s in chunk_starts(len(ids), L, L // 2):
            cid = prefix + ids[s:s + L] + [tok.sep_token_id]
            cl = [-100] * len(prefix) + lab[s:s + L].tolist() + [-100]
            ex.append((cid, cl))
    return ex


def collate(batch, pad):
    n = max(len(a) for a, _ in batch)
    ids = torch.full((len(batch), n), pad); lab = torch.full((len(batch), n), -100); am = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (a, l) in enumerate(batch):
        ids[i, :len(a)] = torch.tensor(a); lab[i, :len(l)] = torch.tensor(l); am[i, :len(a)] = 1
    return ids, am, lab


def train(variant, seed, lr, epochs, bs=16, warmup=0.1, wd=0.01, log=None):
    from transformers import AutoModelForTokenClassification, get_linear_schedule_with_warmup
    items = seed_keep(load_train('synth_train'), seed)
    ex = build_train(items, variant)
    torch.manual_seed(seed); np.random.seed(seed)
    model = AutoModelForTokenClassification.from_pretrained(BASE, num_labels=2).cuda()
    nd = ['bias', 'LayerNorm.weight', 'layernorm', 'norm']
    groups = [dict(params=[p for n, p in model.named_parameters() if not any(k in n for k in nd)], weight_decay=wd),
              dict(params=[p for n, p in model.named_parameters() if any(k in n for k in nd)], weight_decay=0.0)]
    opt = torch.optim.AdamW(groups, lr=lr)
    steps = epochs * math.ceil(len(ex) / bs)
    sch = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)
    g = torch.Generator().manual_seed(seed); pad = get_tok().pad_token_id
    model.train(); t0 = time.time(); step = 0
    for ep in range(epochs):
        perm = torch.randperm(len(ex), generator=g).tolist(); run = 0.0; nb = 0
        for i in range(0, len(ex), bs):
            ids, am, lab = collate([ex[j] for j in perm[i:i + bs]], pad)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(input_ids=ids.cuda(), attention_mask=am.cuda(), labels=lab.cuda())
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            run += out.loss.item(); nb += 1; step += 1
            if step % 50 == 0 and log:
                log(f'  {variant} s{seed} lr{lr} ep{ep} step{step}/{steps} loss{run / nb:.4f} {time.time() - t0:.0f}s')
        if log:
            log(f'{variant} s{seed} lr{lr} epoch {ep} mean_loss {run / nb:.4f} n_items {len(items)} n_chunks {len(ex)} {time.time() - t0:.0f}s')
    model.eval()
    return model


@torch.no_grad()
def score_items(model, items, variant):
    """batch 1 (one document per forward; all chunks of one long document form one batch). Returns per-k scores, times, ntok."""
    tok = get_tok(); pad = tok.pad_token_id
    res = {8: [], 1: [], 'all': []}; times = []; ntoks = []
    for x in items:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        prefix, ids, _, valid, L = encode(tok, x['task'], x['data'], variant)
        n = len(ids)
        if n == 0:
            z = np.zeros(0)
        else:
            st = chunk_starts(n, L, L // 2)
            batch = [(prefix + ids[s:s + L] + [tok.sep_token_id], []) for s in st]
            bid, am, _ = collate(batch, pad)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg = model(input_ids=bid.cuda(), attention_mask=am.cuda()).logits.float()
            zc = (lg[..., 1] - lg[..., 0]).cpu().numpy()
            own = central_assign(n, st, L)
            pos = np.arange(n) - np.array(st)[own] + len(prefix)
            z = zc[own, pos][valid]
        nv = len(z)
        res[8].append(window_max(z, 8)); res[1].append(window_max(z, 1)); res['all'].append(window_max(z, max(nv, 1)))
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0); ntoks.append(n)
    return res, times, ntoks


def method_names(variant):
    b = 'deberta_tok' if variant == 'tok' else 'deberta_tok_task'
    return {8: b, 1: b + '_k1', 'all': b + '_mean'}


def ckpt_dir(variant, seed):
    return CKPT / f'{variant}_s{seed}'


def logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    def log(m):
        line = f'[{time.strftime("%H:%M:%S")}] {m}'; print(line, flush=True)
        open(path, 'a').write(line + '\n')
    return log


def dev_auc(items_lab, scores):
    """sanity only, never called for ho_* sets."""
    from sklearn.metrics import roc_auc_score
    by = {}
    for x, s in zip(items_lab, scores):
        g = x.get('subset') or x.get('suite') or x['source']
        by.setdefault(g, ([], []))[0].append(x['label']); by[g][1].append(s)
    return {g: float(roc_auc_score(y, s)) for g, (y, s) in by.items() if len(set(y)) == 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'score', 'select'])
    ap.add_argument('--variant', choices=['tok', 'task'], required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--sets', nargs='*', default=DEV_SETS)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    log = logger(ROOT / 'results/r3/text_logs' / f'deberta_{a.variant}.log')
    if a.cmd == 'select':
        grid = [(lr, ep) for lr in (1e-5, 2e-5, 5e-5) for ep in (2, 3)]
        sel = {}
        for lr, ep in grid:
            m = train(a.variant, 0, lr, ep, log=log); r = {}
            for s in ('synth_val', 'bipia_dev'):
                items = load_train(s)
                res, _, _ = score_items(m, items, a.variant)
                r[s] = dev_auc(items, res[8])
            vals = [v for s in r for v in r[s].values()]
            r['macro'] = float(np.mean(vals)); sel[f'lr{lr}_ep{ep}'] = r
            log(f'SELECT {a.variant} lr{lr} ep{ep} macroAUC(synth_val,bipia_dev groups, k=8) {r["macro"]:.4f} {json.dumps(r)}')
            del m; torch.cuda.empty_cache()
        f = ROOT / 'results/r3/text_logs' / f'select_{a.variant}.json'; json.dump(sel, open(f, 'w'), indent=1)
        best = max(sel, key=lambda k: sel[k]['macro']); log(f'SELECT {a.variant} best {best}')
        return
    cd = ckpt_dir(a.variant, a.seed)
    if a.cmd == 'train':
        m = train(a.variant, a.seed, a.lr, a.epochs, log=log)
        cd.mkdir(parents=True, exist_ok=True); m.save_pretrained(cd)
        json.dump(dict(variant=a.variant, seed=a.seed, lr=a.lr, epochs=a.epochs, precision='bf16 autocast, fp32 weights', bs=16, warmup=0.1, wd=0.01, max_len=MAX_LEN,
                       task_cap=TASK_CAP, base=BASE_ID, base_path=BASE), open(cd / 'train_cfg.json', 'w'))
        log(f'saved {cd}')
        return
    from transformers import AutoModelForTokenClassification
    tc = json.load(open(cd / 'train_cfg.json'))
    m = AutoModelForTokenClassification.from_pretrained(cd).cuda().eval()
    names = method_names(a.variant)
    gpu = torch.cuda.get_device_name(0)
    for s in a.sets:
        items = load_unlabeled(s)
        res, times, ntoks = score_items(m, items, a.variant)
        tim = timing_summary(times, ntoks)
        for k, meth in names.items():
            cfg = dict(train=tc, aggregation=f'window_max k={k} over data-token logit (class1-class0)',
                       chunking='L data tokens per chunk (L=512-specials-task), stride L//2, most-central chunk per token',
                       input='data only' if a.variant == 'tok' else 'pair (task, data); task capped 256 tokens (head128+tail128)',
                       gpu=gpu, batch='1 document per forward', timing=tim)
            write_score(meth, s, [x['id'] for x in items], res[k], a.seed, cfg, times)
        log(f'scored {a.variant} s{a.seed} {s} n={len(items)} median {tim["median_s"] * 1000:.1f}ms maxlen {tim["max_len_tokens"]} {tim["max_len_item_s"] * 1000:.1f}ms')


if __name__ == '__main__':
    main()
