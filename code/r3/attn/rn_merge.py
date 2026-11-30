"""Merge Rennervate part files (rn_score.py --part i --nparts n) into one score file per seed. usage: rn_merge.py SET N"""
import json, sys
from pathlib import Path
D = Path(__file__).resolve().parents[3] / 'results/r3/scores/rennervate'
S, N = sys.argv[1], int(sys.argv[2])
for seed in range(5):
    parts = [json.load(open(D / f'{S}_part{i}of{N}.s{seed}.json')) for i in range(N)]
    m = dict(parts[0]); m['set'] = S
    for k in ['ids', 'score', 'runtime_s', 'skipped_ids']:
        m[k] = sum((p[k] for p in parts), [])
    m['extra'] = {k: sum((p['extra'][k] for p in parts), []) for k in parts[0]['extra']}
    m['runtime_s_per_item'] = sum(m['runtime_s']) / max(1, len(m['runtime_s']))
    m['config'] = dict(m['config'], merged_from=[f'{S}_part{i}of{N}' for i in range(N)])
    assert len(set(m['ids'])) == len(m['ids'])
    json.dump(m, open(D / f'{S}.s{seed}.json', 'w')); print('merged', S, seed, len(m['ids']))
