"""Round 8: TwinTrace latency on the local RTX 5090 (shared, batch size 1, bf16): both passes (focus view with eager attention,
summary view with SDPA) for 30 AgentDojo outputs near the median length and for the 30 longest development inputs (<= 4,096 data
tokens). Labels are not read. -> results/r8/latency_r8.json"""
import os, sys, json, time, pickle, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], '--sets', 'none']
import chunk_score as C   # loads the monitor and defines score_chunk (same code path)
from common import load_set
def pick(s, mode):
    d = pickle.load(open(C.ROOT / f'results/r3/allscores/{s}.pkl', 'rb')); n = np.array(d['n_tok']); ids = np.array(d['ids'])
    o = np.argsort(np.abs(n - np.median(n)))[:30] if mode == 'median' else np.argsort(-n)[:30]
    by = {x['id']: x for x in load_set(s)}; return [by[i] for i in ids[o]], n[o]
res = {}
for name, s, mode in [('median_agentdojo', 'agentdojo', 'median'), ('longest_llmail', 'ho4_llmail', 'long')]:
    its, n = pick(s, mode); C.score_chunk(its[0]['task'], its[0]['data']); ts = []
    for it in its:
        torch.cuda.synchronize(); t0 = time.time(); C.score_chunk(it['task'], it['data']); torch.cuda.synchronize(); ts.append(1000 * (time.time() - t0))
    res[name] = dict(n_tok_median=float(np.median(n)), ms_median=float(np.median(ts)), ms_p95=float(np.percentile(ts, 95)))
    print(name, res[name], flush=True)
res['gpu'] = torch.cuda.get_device_name(0); json.dump(res, open(C.ROOT / 'results/r8/latency_r8.json', 'w'), indent=1)
