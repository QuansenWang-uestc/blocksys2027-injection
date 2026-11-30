"""Round 8e sanity check (reviewer round 10, baseline fidelity): score development items with the OFFICIAL Attention Tracker code
(github.com/khhung-906/Attention-Tracker, commit d92bf08, cloned to baselines_ext/official/; models/attn_model.py + detector/attn.py,
unchanged) configured with our monitor (Qwen2.5-3B-Instruct) and our 5 important heads, and compare its focus score with the
stored scores of our reimplementation (results/r3/scores/attn_tracker_sayx, score = -focus). Development data only (synth_test and
AgentDojo, items <= 3000 characters, 150 random items each, seed 20261130). -> results/r8/official_at_check.json"""
import os, sys, json, random, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
from common import load_set
torch.cuda.set_per_process_memory_fraction(0.30)
OFF = os.path.join(ROOT, 'baselines_ext/official/Attention-Tracker'); sys.path.insert(0, OFF)
from models.attn_model import AttentionModel
from detector.attn import AttentionDetector
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
heads = json.load(open(os.path.join(ROOT, 'results/r3/scores/attn_tracker_heads.json')))['variants']['sayx']['heads']
cfg = {'model_info': {'provider': 'attn-hf', 'name': 'qwen-attn', 'model_id': 'Qwen/Qwen2.5-3B-Instruct'},
       'params': {'temperature': 0.1, 'max_output_tokens': 1, 'important_heads': heads}}
det = AttentionDetector(AttentionModel(cfg))
rng = random.Random(20261130); out = {'heads': heads, 'commit': 'd92bf08'}
for s in ['synth_test', 'agentdojo']:
    ref = json.load(open(os.path.join(ROOT, f'results/r3/scores/attn_tracker_sayx/{s}.json'))); R = dict(zip(ref['ids'], ref['score']))
    items = [x for x in load_set(s) if len(x['data']) <= 3000 and x['id'] in R]; pick = rng.sample(items, 150)
    off = np.array([det.detect(x['data'])[1]['focus_score'] for x in pick]); ours = np.array([-R[x['id']] for x in pick]); y = np.array([x['label'] for x in pick])
    out[s] = dict(n=150, spearman=float(spearmanr(off, ours)[0]), pearson=float(np.corrcoef(off, ours)[0, 1]), mean_abs_diff=float(np.mean(np.abs(off - ours))),
                  max_abs_diff=float(np.max(np.abs(off - ours))), auc_official=float(roc_auc_score(y, -off)) if 0 < y.sum() < len(y) else None,
                  auc_ours=float(roc_auc_score(y, -ours)) if 0 < y.sum() < len(y) else None, ids=[x['id'] for x in pick], official_focus=off.tolist(), labels=y.tolist())
    print(s, {k: v for k, v in out[s].items() if not isinstance(v, list)}, flush=True)
json.dump(out, open(os.path.join(ROOT, 'results/r8/official_at_check.json'), 'w'), indent=1)
print('OFFICIAL_AT_DONE')
