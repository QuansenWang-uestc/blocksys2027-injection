"""Sanity check of the scoring servers on 3 dev items of data/built/agentdojo.jsonl (dev set): prints the scores only."""
import sys, json, requests
items = [json.loads(l) for l in open(sys.argv[1])][:2] + [json.loads(l) for l in open(sys.argv[1]) if '"label": 1' in l][:1]
for port in sys.argv[2].split(','):
    for x in items:
        r = requests.post(f'http://127.0.0.1:{port}/', json=dict(task=x['task'], data=x['data'])).json()
        print(port, x['id'], {k: r.get(k) for k in ['smp', 'tt', 'pis', 'meanpool', 'protectai_safety', 'n_tok', 't_monitor', 't_protectai', 'cached']})
