"""Round 6b: fill results/r6/selection_r6b.json into results/r6/prespec_r6b_draft.md, add artefact hashes, write
results/r6/prespec_r6b.md (read-only) and append 'sha256_r6b <hash>' to logs/prereg_hash.txt. Refuses to run twice or after any run."""
import json, hashlib, os, stat, time, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/r6/prespec_r6b.md'
assert not OUT.exists(), 'prespec_r6b.md already exists'
assert not (ROOT / 'results/r6/confirm6.done').exists(), 'confirmation already started'
B = json.load(open(ROOT / 'results/r6/selection_r6b.json')); S = json.load(open(ROOT / 'results/r6/selection_r6.json'))
f = lambda r: f"dev macro TPR1 {r['macro_tpr1']:.3f}, worst group {r['min_tpr1']:.3f}, macro AUC {r['macro_auc']:.3f}"
sel = [f"- NOSPAN-2 = `{B['nospan2']}` ({f(B['nospan'][B['nospan2']])}).", f"- NOSPAN-3 = `{B['nospan3']}` ({f(B['nospan'][B['nospan3']])}).",
       f"- AT+PIS: {f(B['fixed']['at+pis'])}; AT+PIS+TT: {f(B['fixed']['at+pis+tt'])}.",
       f"- Best single detector on development data: `{B['best_single']}` (= B*).",
       f"- For reference, TriView+T (R4k8): {f(S['recipes'][S['recipe']])}."]
s = open(ROOT / 'results/r6/prespec_r6b_draft.md').read()
s = s.replace('(DRAFT; final copy = prespec_r6b.md, hashed)', f'(final, written {time.strftime("%Y-%m-%d %H:%M")} CST)').replace('__SELECTION__', '\n'.join(sel))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
arts = ['results/r6/prespec_r6.md', 'results/r6/selection_r6.json', 'results/r6/selection_r6b.json'] + \
       sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / 'code/r6/*.py')) + glob.glob(str(ROOT / 'code/r6/*.sh'))) + \
       sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / 'data/sealed/ho6_*_labels.jsonl')))
s = s.replace('__ARTEFACT_HASHES__', '\n'.join(f'- {a}: {sha(ROOT / a)}' for a in arts))
assert '__' not in s.replace('__init__', ''), 'unfilled placeholder'
OUT.write_text(s); h = sha(OUT)
with open(ROOT / 'logs/prereg_hash.txt', 'a') as fh: fh.write(f'sha256_r6b {h}  results/r6/prespec_r6b.md  {time.strftime("%F %T")}\n')
os.chmod(OUT, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
print('sha256_r6b', h)
