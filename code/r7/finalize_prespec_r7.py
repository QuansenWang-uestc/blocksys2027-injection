"""Round 7: fill results/r7/selection_r7.json into results/r7/prespec_r7_draft.md, add artefact hashes, write results/r7/prespec_r7.md
(read-only) and append 'sha256_r7 <hash>' to logs/prereg_hash.txt. Refuses to run twice or after the confirmation started."""
import json, hashlib, os, stat, time, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/r7/prespec_r7.md'
assert not OUT.exists() and not (ROOT / 'results/r7/confirm7.done').exists()
S = json.load(open(ROOT / 'results/r7/selection_r7.json'))
f = lambda r: f"macro TPR1 {r['macro_tpr1']:.3f}, worst group {r['min_tpr1']:.3f}, macro AUC {r['macro_auc']:.3f}"
ev = '\n'.join(f"- {n}: 18 dev groups {f(S['dev18'][k])}; ho6 alone {f(S['ho6'][k])}" for n, k in
               [('TwinTrace', 'twintrace'), ('TriView (R3k8)', 'triview_R3k8'), ('TriView+T (R4k8)', 'triviewT_R4k8'),
                ('Attention Tracker (AT)', 'single_attn_tracker_sayx'), ('PIS', 'single_pis')])
b = S['best_single_dev18']
s = open(ROOT / 'results/r7/prespec_r7_draft.md').read()
s = s.replace('(DRAFT; final copy = prespec_r7.md, hashed)', f'(final, written {time.strftime("%Y-%m-%d %H:%M")} CST)').replace('__DEVEVIDENCE__', ev)
s = s.replace('__BEST__', f"`{b}`, {f(S['dev18']['single_' + b])}")
s = s.replace('__P4__', '' if b == 'attn_tracker_sayx' else f'P4 TwinTrace > best single on the 18 development groups = `{b}`')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
arts = sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / 'code/r7/*.py')) + glob.glob(str(ROOT / 'code/r7/*.sh'))) + \
       ['code/r6/r6_lib.py', 'results/r7/selection_r7.json', 'results/r3/fuse_params_r4.json', 'results/probes/qwen3b_smp_final.pt',
        'results/probes/qwen3b_last_final.pkl', 'results/frozen_config.json', 'results/r3/scores/attn_tracker_heads.json',
        'data/heldout_raw/deepset/train.parquet', 'data/heldout_raw/deepset/test.parquet', 'data/heldout_raw/safeguard/train.parquet',
        'data/heldout_raw/safeguard/test.parquet'] + \
       sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / 'data/built/ho7_*.jsonl')) + glob.glob(str(ROOT / 'data/sealed/ho7_*_labels.jsonl')))
s = s.replace('__ARTEFACT_HASHES__', '\n'.join(f'- {a}: {sha(ROOT / a)}' for a in arts))
assert '__' not in s.replace('__init__', ''), 'unfilled placeholder'
OUT.write_text(s); h = sha(OUT)
with open(ROOT / 'logs/prereg_hash.txt', 'a') as fh: fh.write(f'sha256_r7 {h}  results/r7/prespec_r7.md  {time.strftime("%F %T")}\n')
os.chmod(OUT, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
print('sha256_r7', h)
