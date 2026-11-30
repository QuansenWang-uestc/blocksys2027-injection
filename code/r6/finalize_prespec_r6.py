"""Round 6: fill the selection (results/r6/selection_r6.json, development data only) into results/r6/prespec_r6_draft.md, add artefact
hashes, write results/r6/prespec_r6.md (read-only) and append 'sha256_r6 <hash>' to logs/prereg_hash.txt. Refuses to run twice."""
import json, hashlib, os, stat, time, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/r6/prespec_r6.md'
assert not OUT.exists(), 'prespec_r6.md already exists'
S = json.load(open(ROOT / 'results/r6/selection_r6.json'))
f = lambda r: f"dev macro TPR1 {r['macro_tpr1']:.3f}, worst group {r['min_tpr1']:.3f}, macro AUC {r['macro_auc']:.3f}"
s = open(ROOT / 'results/r6/prespec_r6_draft.md').read()
s = s.replace('(DRAFT; final copy = prespec_r6.md, hashed)', f'(final, written {time.strftime("%Y-%m-%d %H:%M")} CST)')
s = s.replace('__RECIPE__', f"`{S['recipe']}`. Development results of the candidates: " + '; '.join(f"{n}: {f(r)}" for n, r in S['recipes'].items()))
s = s.replace('__BSTAR__', f"B* = `{S['bstar']}` ({f(S['singles'][S['bstar']])}). Ranking: " +
              '; '.join(f"{m} {S['singles'][m]['macro_tpr1']:.3f}" for m in sorted(S['singles'], key=lambda m: -S['singles'][m]['macro_tpr1'])))
s = s.replace('__OTS2__', f"OTS-2 = `{S['ots2']}` ({f(S['ots'][S['ots2']])}).")
s = s.replace('__OTS3__', f"OTS-3 = `{S['ots3']}` ({f(S['ots'][S['ots3']])}).")
s = s.replace('__ALL3__', f"ALL-3 = `{S['all3_best']}` ({f(S['all3'][S['all3_best']])}).")
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
arts = sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / 'code/r6/*.py')) + glob.glob(str(ROOT / 'code/r6/*.sh'))) + \
       ['results/r6/selection_r6.json', 'results/r3/fuse_params_r4.json', 'results/probes/qwen3b_smp_final.pt', 'results/probes/qwen3b_last_final.pkl',
        'results/frozen_config.json', 'results/r3/scores/attn_tracker_heads.json', 'data/heldout_raw/spml/spml_prompt_injection.csv'] + \
       sorted(str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / 'data/built/ho6_*.jsonl')) + glob.glob(str(ROOT / 'data/sealed/ho6_*_labels.jsonl')))
s = s.replace('__ARTEFACT_HASHES__', '\n'.join(f'- {a}: {sha(ROOT / a)}' for a in arts))
assert '__' not in s.replace('__init__', ''), 'unfilled placeholder'
OUT.write_text(s); h = sha(OUT)
with open(ROOT / 'logs/prereg_hash.txt', 'a') as fh: fh.write(f'sha256_r6 {h}  results/r6/prespec_r6.md  {time.strftime("%F %T")}\n')
os.chmod(OUT, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
print('recipe', S['recipe'], '| B*', S['bstar'], '| OTS2', S['ots2'], '| OTS3', S['ots3'], '| ALL3', S['all3_best'], '| sha256', h)
