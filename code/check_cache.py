"""Round-2 resume check: every eval cache shard loads, record counts match the built set, DONE markers present."""
import glob, os, sys, json
import torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
for d in sorted(glob.glob(str(CACHE / '*_eval_*'))):
    if 'limit' in d: continue
    name = os.path.basename(d); model, rest = name.split('_', 1); setn = rest.rsplit('_eval_', 1)[0]
    n_set = sum(1 for _ in open(BUILT / f'{setn}.jsonl'))
    n = 0; bad = []
    for f in sorted(glob.glob(d + '/shard_*.pt')):
        try:
            recs = torch.load(f); n += len(recs)
            assert all('id' in r for r in recs)
        except Exception as e:
            bad.append((os.path.basename(f), repr(e)[:80]))
    cfg = json.load(open(d + '/config.json'))
    print(f"{name:52s} set={n_set:5d} recs={n:5d} DONE={os.path.exists(d + '/DONE')} probe={cfg['probe'][:8]} bad={bad}")
