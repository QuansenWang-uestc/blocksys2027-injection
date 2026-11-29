"""Count AgentDojo test items per suite and label after the length filter (main monitor).
Writes results/adojo_suite_counts.json atomically. CPU only; reads the stored evaluation shards.
Usage: count_suites.py [MODEL]"""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from eval_lib import *

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'qwen3b'
PF = str(ROOT / f'results/probes/{MODEL}_smp_final.pt')
items = {x['id']: x for x in load_set('agentdojo')}
c = collections.Counter()
for r in load_eval(MODEL, 'agentdojo', PF):
    x = items[r['id']]
    key = '%s|%s' % (x['suite'], 'skipped' if r.get('skipped') else ('pos' if x['label'] == 1 else 'clean'))
    c[key] += 1
out = ROOT / f'results/adojo_suite_counts_{MODEL}.json'
tmp = str(out) + '.tmp'
json.dump(dict(model=MODEL, counts=dict(sorted(c.items()))), open(tmp, 'w'), indent=1)
os.replace(tmp, out)
print(out, dict(sorted(c.items())))
