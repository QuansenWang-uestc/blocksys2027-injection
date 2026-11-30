"""Round 4 (prespec_r4). Fill B* (rule of the pre-specification: highest development macro TPR@1%FPR among baselines, ties by macro AUC) from
results/r3/metrics_dev10.json and B_ho from metrics_confirm.json, add artefact hashes, write experiments/prespec_r4.md (read-only) and
append 'sha256_r4 <hash>' to logs/prereg_hash.txt. Refuses to run twice."""
import json, hashlib, os, stat, time, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments/prespec_r4.md'
assert not OUT.exists(), 'prespec_r4.md already exists'
BASELINES = ['deberta_tok_task', 'deberta_tok', 'rennervate', 'attn_tracker_sayx', 'attn_tracker', 'tt', 'tt_win128', 'pis',
             'pis_win128', 'meanpool_doc_L4', 'meanpool_tok', 'piguard', 'protectai', 'bge', 'ppl_w16', 'ppl_mean', 'kad']
MD = json.load(open(ROOT / 'results/r3/metrics_dev10.json')); MC = json.load(open(ROOT / 'results/r3/metrics_confirm.json'))
S = MD['summary']
missing = [b for b in BASELINES if b not in S]
assert not missing, f'baselines missing on the development pool: {missing}'
rank = sorted(BASELINES, key=lambda b: (-S[b]['macro_tpr1'][0], -S[b]['macro_auc'][0]))
b1 = rank[0]
SC = MC['summary']; rank_ho = sorted(BASELINES, key=lambda b: (-SC[b]['macro_tpr1'][0], -SC[b]['macro_auc'][0])); bho = rank_ho[0]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
arts = ['code/r3/r3_metrics.py', 'code/r3/strata_r4.py', 'code/r3/r3_fuse.py', 'code/r3/r4_fuse.py', 'code/r3/r3_scores.py', 'code/r3/build_heldout4.py',
        'results/r3/fuse_params.json', 'results/r3/fuse_params_r4.json', 'results/probes/qwen3b_last_final.pkl', 'results/r3/metrics_confirm.json', 'results/frozen_config.json', 'results/probes/qwen3b_smp_final.pt',
        'results/r3/scores/attn_tracker_heads.json', 'results/r3/metrics_dev10.json'] + \
       sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / 'data/sealed/ho4_*_labels.jsonl')))
s = open(ROOT / 'experiments/prespec_r4_draft.md').read()
s = s.replace('(DRAFT; final copy = prespec_r4.md, hashed)', f'(final, written {time.strftime("%Y-%m-%d %H:%M %Z")})')
s = s.replace('B* = __BSTAR__.', f'B* = `{b1}` (10-group dev macro TPR1 {S[b1]["macro_tpr1"][0]:.3f}, AUC {S[b1]["macro_auc"][0]:.3f}).\n  Development ranking (macro TPR1 / AUC): ' + '; '.join(f'{b} {S[b]["macro_tpr1"][0]:.3f}/{S[b]["macro_auc"][0]:.3f}' for b in rank))
s = s.replace('B_ho = __BHO__.', f'B_ho = `{bho}` (round-3 held-out macro TPR1 {SC[bho]["macro_tpr1"][0]:.3f}, AUC {SC[bho]["macro_auc"][0]:.3f}).\n  Round-3 held-out ranking: ' + '; '.join(f'{b} {SC[b]["macro_tpr1"][0]:.3f}/{SC[b]["macro_auc"][0]:.3f}' for b in rank_ho))
s = s.replace('__ARTEFACT_HASHES__', '\n'.join(f'- {a}: {sha(ROOT / a)}' for a in arts))
assert '__' not in s.replace('__init__', ''), 'unfilled placeholder'
OUT.write_text(s)
h = sha(OUT)
with open(ROOT / 'logs/prereg_hash.txt', 'a') as f: f.write(f'sha256_r4 {h}  experiments/prespec_r4.md  {time.strftime("%F %T")}\n')
os.chmod(OUT, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
print('B* =', b1, '| B_ho =', bho, '| sha256', h)
