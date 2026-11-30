"""Fill B* (rule of the pre-specification: highest development macro TPR@1%FPR among baselines, ties by macro AUC) from
results/r3/metrics_dev.json, add the sha256 of the frozen artefacts, write experiments/prespec_r3.md (read-only) and
append 'sha256_r3 <hash>' to logs/prereg_hash.txt. Refuses to run twice."""
import json, hashlib, os, stat, time, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments/prespec_r3.md'
assert not OUT.exists(), 'prespec_r3.md already exists'
BASELINES = ['deberta_tok_task', 'deberta_tok', 'rennervate', 'attn_tracker_sayx', 'attn_tracker', 'tt', 'tt_win128', 'pis',
             'pis_win128', 'meanpool_doc_L4', 'meanpool_tok', 'piguard', 'protectai', 'bge', 'ppl_w16', 'ppl_mean', 'kad']
MD = json.load(open(ROOT / 'results/r3/metrics_dev.json'))
S = MD['summary']
missing = [b for b in BASELINES if b not in S]
assert not missing, f'baselines missing on the development pool: {missing}'
rank = sorted(BASELINES, key=lambda b: (-S[b]['macro_tpr1'][0], -S[b]['macro_auc'][0]))
b1, b2 = rank[0], rank[1]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
arts = ['code/r3/r3_metrics.py', 'code/r3/strata_r3.py', 'code/r3/r3_fuse.py', 'code/r3/r3_scores.py', 'code/r3/build_heldout.py',
        'results/r3/fuse_params.json', 'results/frozen_config.json', 'results/probes/qwen3b_smp_final.pt',
        'results/r3/scores/attn_tracker_heads.json', 'results/r3/metrics_dev.json'] + \
       sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / 'data/sealed/*_labels.jsonl')))
s = open(ROOT / 'experiments/prespec_r3_draft.md').read()
s = s.replace('(DRAFT; final copy = prespec_r3.md, hashed)', f'(final, written {time.strftime("%Y-%m-%d %H:%M %Z")})')
s = s.replace('B* = __BSTAR__ (dev macro TPR1 __BSTAR_TPR1__, AUC __BSTAR_AUC__). Runner-up: __B2__.',
              f'B* = `{b1}`\n(dev macro TPR1 {S[b1]["macro_tpr1"][0]:.3f}, AUC {S[b1]["macro_auc"][0]:.3f}). Runner-up: `{b2}` '
              f'(TPR1 {S[b2]["macro_tpr1"][0]:.3f}, AUC {S[b2]["macro_auc"][0]:.3f}).\n'
              'Development ranking (macro TPR1 / AUC): ' + '; '.join(f'{b} {S[b]["macro_tpr1"][0]:.3f}/{S[b]["macro_auc"][0]:.3f}' for b in rank))
s = s.replace('__ARTEFACT_HASHES__', '\n'.join(f'- {a}: {sha(ROOT / a)}' for a in arts))
assert '__' not in s.replace('__init__', ''), 'unfilled placeholder'
OUT.write_text(s)
h = sha(OUT)
with open(ROOT / 'logs/prereg_hash.txt', 'a') as f: f.write(f'sha256_r3 {h}  experiments/prespec_r3.md  {time.strftime("%F %T")}\n')
os.chmod(OUT, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
print('B* =', b1, '| runner-up', b2, '| sha256', h)
