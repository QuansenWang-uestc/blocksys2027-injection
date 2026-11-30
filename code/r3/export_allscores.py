"""Export results/r3/allscores/<set>.pkl to results/r3/allscores_json/<set>.json.gz (ids, n_tok, scores per method|seed)
so that the release contains every per-item score without pickles. Labels are not included (held-out labels: data/sealed)."""
import gzip, json, pickle, glob, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'; O = ROOT / 'results/r3/allscores_json'
O.mkdir(exist_ok=True)
for f in sorted(A.glob('*.pkl')):
    d = pickle.load(open(f, 'rb'))
    out = dict(ids=list(d['ids']), n_tok=[int(x) for x in d['n_tok']], n_skipped=int(d.get('n_skipped', 0)),
               scores={f'{m}|{s}': [None if x != x else float(x) for x in v] for (m, s), v in d['scores'].items()})
    with gzip.open(O / (f.stem + '.json.gz'), 'wt') as g: json.dump(out, g)
    print('exported', f.stem, len(out['ids']), len(out['scores']))
