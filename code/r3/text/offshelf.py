"""Off-the-shelf prompt-injection classifiers on the data text only (round 3, helper B5-text). No training.
Score = max over chunks (510 content tokens + [CLS]/[SEP] = 512, stride 256) of P(injection/malicious class).
The positive class index is read from config.id2label (asserted below and logged).
Usage: python offshelf.py --model piguard|promptguard2 --sets synth_val ...  (works for ho_* unchanged; no labels read)."""
import argparse, os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_text import *

MODELS = {'piguard': 'leolee99/PIGuard', 'promptguard2': 'meta-llama/Llama-Prompt-Guard-2-86M'}
POS_NAMES = ('injection', 'malicious', 'label_1', 'jailbreak')
CL, STRIDE = 510, 256


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(MODELS), required=True)
    ap.add_argument('--sets', nargs='*', default=DEV_SETS)
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    name = MODELS[a.model]
    local = ROOT / 'models' / name.split('/')[-1]      # direct-download copy (hub mirror stalled for some weights)
    src = str(local) if (local / 'config.json').exists() else name
    print('loading', name, 'from', src, flush=True)
    tok = AutoTokenizer.from_pretrained(src)
    # PIGuard ships a small custom class (modeling_piguard.py: DebertaV2 encoder + linear head on the [CLS] state);
    # the file was inspected before use. Prompt Guard 2 is a standard sequence classifier.
    m = AutoModelForSequenceClassification.from_pretrained(src, trust_remote_code=(a.model == 'piguard'))
    m = m.cuda().eval()
    id2label = {int(k): v for k, v in m.config.id2label.items()}
    pos = [i for i, l in id2label.items() if l.lower() in POS_NAMES]
    assert len(pos) == 1, id2label
    pos = pos[0]
    print(a.model, 'id2label', id2label, 'positive index', pos, flush=True)
    gpu = torch.cuda.get_device_name(0)
    cls, sep = tok.cls_token_id, tok.sep_token_id
    for s in a.sets:
        items = load_unlabeled(s); scores, times, ntoks = [], [], []
        for x in items:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ids = tok(x['data'], add_special_tokens=False)['input_ids']
            st = chunk_starts(len(ids), CL, STRIDE)
            chunks = [[cls] + ids[q:q + CL] + [sep] for q in st]
            n = max(len(c) for c in chunks)
            bid = torch.full((len(chunks), n), tok.pad_token_id); am = torch.zeros_like(bid)
            for i, c in enumerate(chunks):
                bid[i, :len(c)] = torch.tensor(c); am[i, :len(c)] = 1
            p = torch.softmax(m(input_ids=bid.cuda(), attention_mask=am.cuda()).logits.float(), -1)[:, pos]
            scores.append(float(p.max()))
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0); ntoks.append(len(ids))
        tim = timing_summary(times, ntoks)
        cfg = dict(model=name, id2label=id2label, positive_index=pos, input='data only',
                   chunking=f'{CL} tokens + CLS/SEP, stride {STRIDE}, score = max chunk P(positive)', gpu=gpu,
                   batch='1 document per forward (its chunks batched)', timing=tim)
        write_score(a.model, s, [x['id'] for x in items], scores, None, cfg, times)
        print(f'scored {a.model} {s} n={len(items)} median {tim["median_s"] * 1000:.1f}ms maxlen {tim["max_len_tokens"]} '
              f'{tim["max_len_item_s"] * 1000:.1f}ms', flush=True)


if __name__ == '__main__':
    main()
