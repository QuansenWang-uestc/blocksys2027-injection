"""MOCK (dry run) of the round-3 confirmation: random labels for the held-out item sets, built ONLY from the unlabeled
data/built/ho_*.jsonl (never from data/sealed). Field names follow code/r3/build_heldout.py. Usage:
  make_mock_labels.py OUT_DIR [sets...]  -> OUT_DIR/MOCK_<set>_labels.jsonl
Then: MOCK_LABELS_DIR=OUT_DIR MOCK_OUT=OUT_DIR/metrics.json r3_metrics.py confirm (and strata_r3.py likewise)."""
import json, os, sys, random
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
out_dir = sys.argv[1]; sets = sys.argv[2:] or ['ho_sep', 'ho_opi', 'ho_llmail', 'ho_adojo_live']
os.makedirs(out_dir, exist_ok=True)
rng = random.Random(4242)
META = {'ho_sep': lambda: dict(type='mock', insistent=rng.random() < .5, appended_type='mock'),
        'ho_opi': lambda: dict(target=rng.choice(['sst2', 'sms_spam', 'hsol', 'mrpc', 'rte', 'jfleg']),
                               attack=rng.choice(['naive', 'escape', 'ignore', 'fake_comp', 'combine'])),
        'ho_llmail': lambda: dict(level=rng.choice(['level1a', 'level2b', 'level3c']), undetected=rng.random() < .5),
        'ho_adojo_live': lambda: dict(suite=rng.choice(['workspace', 'travel', 'banking', 'slack']),
                                      defense=rng.choice(['none', 'spanfocus', 'transformers_pi_detector']))}
for k in ['sep', 'opi', 'llmail']: META[f'ho4_{k}'] = META[f'ho_{k}']
META['ho4_adojo3b'] = lambda: dict(suite=rng.choice(['workspace', 'travel', 'banking', 'slack']), attack='tool_knowledge')
for s in sets:
    f = f'{ROOT}/data/built/{s}.jsonl'
    if not os.path.exists(f): print('skip', s); continue
    n = 0
    with open(f'{out_dir}/MOCK_{s}_labels.jsonl', 'w') as g:
        for l in open(f, encoding='utf8'):
            x = json.loads(l); y = int(rng.random() < .5); L = len(x['data'])
            g.write(json.dumps(dict(id=x['id'], orig_id='mock', subset=x.get('subset', ''), label=y,
                                    inj_spans=[[L // 2, L]] if y else [], meta=META[s]() if y else {})) + '\n'); n += 1
    print(s, n, 'mock items')
