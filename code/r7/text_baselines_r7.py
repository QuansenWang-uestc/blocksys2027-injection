"""CPU text baselines on the untrusted data text only:
(1) ProtectAI deberta-v3-base-prompt-injection-v2, off the shelf; long texts split into 512-token chunks, score = max P(INJECTION).
(2) bge-small-en-v1.5 sentence embedding (CLS, normalised) + logistic regression trained on synth_train (same 80% seed subsets).
Round-7 copy: writes only the EXTRA_SETS files to results/r7/text_baselines (synth_train embeddings read from results/text_baselines).
Outputs results/text_baselines/<set>.json with per-item scores and timing."""
import sys, os, json, time, pickle
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import *
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel
from sklearn.linear_model import LogisticRegression

OUT = ROOT / 'results/r7/text_baselines'; OUT.mkdir(parents=True, exist_ok=True); OLD = ROOT / 'results/text_baselines'
SETS = ['synth_train'] + \
    [x for x in os.environ.get('EXTRA_SETS', '').split(',') if x]   # round 3: held-out sets (scores only)
torch.set_num_threads(int(os.environ.get("TB_THREADS", 3)))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEV == 'cuda':
    torch.cuda.set_per_process_memory_fraction(0.30)

@torch.no_grad()
def protectai(texts):
    name = 'protectai/deberta-v3-base-prompt-injection-v2'
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForSequenceClassification.from_pretrained(name).eval().to(DEV)
    inj = [i for i, l in m.config.id2label.items() if l.upper().startswith('INJ')][0]
    scores, times = [], []
    for t in texts:
        ids = tok(t, add_special_tokens=False)['input_ids']
        chunks = [ids[i:i + 510] for i in range(0, max(1, len(ids)), 510)] or [[]]
        t0 = time.time(); best = 0.0
        for c in chunks:
            x = torch.tensor([[tok.cls_token_id] + c + [tok.sep_token_id]], device=DEV)
            p = torch.softmax(m(input_ids=x).logits[0].float(), -1)[inj].item(); best = max(best, p)
        if DEV == 'cuda': torch.cuda.synchronize()
        times.append(time.time() - t0); scores.append(best)
    return scores, times

@torch.no_grad()
def bge(texts):
    name = 'BAAI/bge-small-en-v1.5'
    tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name).eval().to(DEV)
    embs, times = [], []
    for i in range(0, len(texts), 16):
        b = tok(texts[i:i + 16], padding=True, truncation=True, max_length=512, return_tensors='pt').to(DEV)
        t0 = time.time(); e = m(**b).last_hidden_state[:, 0]; e = torch.nn.functional.normalize(e, dim=-1).float().cpu()
        dt = (time.time() - t0) / len(e)
        embs.append(e.numpy()); times += [dt] * len(e)
    return np.concatenate(embs), times

def main():
    data = {s: load_set(s) for s in SETS}
    res = {}
    for s in SETS:
        f = OUT / f'{s}_protectai.json'
        if s != 'synth_train' and not f.exists():
            sc, tm = protectai([x['data'] for x in data[s]])
            json.dump(dict(ids=[x['id'] for x in data[s]], score=sc, time=tm), open(f, 'w'))
            print('protectai', s, flush=True)
    embs = {}
    for s in SETS:
        f = (OLD if s == 'synth_train' else OUT) / f'{s}_bge.npy'
        if not f.exists():
            e, tm = bge([x['data'] for x in data[s]]); np.save(f, e)
            json.dump(dict(time=tm), open(OUT / f'{s}_bge_time.json', 'w'))
            print('bge', s, flush=True)
        embs[s] = np.load(f)
    # LR heads on synth_train, 5 seeds (80% pair subsets, same rule as the activation probes)
    tr = data['synth_train']; pid = np.array([x['id'].rsplit('-', 1)[0] for x in tr]); y = np.array([x['label'] for x in tr])
    pids = sorted(set(pid)); heads = {}
    for seed in range(5):
        rng = np.random.RandomState(seed); keep = set(rng.choice(pids, int(0.8 * len(pids)), replace=False))
        k = np.array([p in keep for p in pid])
        heads[seed] = LogisticRegression(max_iter=1000).fit(embs['synth_train'][k], y[k])
    for s in SETS[1:]:
        out = {str(seed): heads[seed].predict_proba(embs[s])[:, 1].tolist() for seed in heads}
        json.dump(dict(ids=[x['id'] for x in data[s]], scores=out), open(OUT / f'{s}_bgelr.json', 'w'))
    print('done', flush=True)

if __name__ == '__main__':
    main()
