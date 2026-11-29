"""Compare records of a --limit run (round-2 code, use_cache=False) with the stored round-1 records of the
same items. Usage: check_lowmem.py MODEL SET PROBE_FILE N. Prints max abs differences; exit 1 if any differ."""
import sys, os, glob, json
import torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from eval_lib import probe_sig
M, S, PF, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sig = probe_sig(PF); main = None
for d in sorted(glob.glob(str(CACHE / f'{M}_{S}_eval_*'))):
    if 'limit' in d: continue
    if json.load(open(d + '/config.json'))['probe'] == sig: main = d
old = torch.load(main + '/shard_0000.pt')[:N]
new = []
for f in sorted(glob.glob(main + f'_limit{N}/shard_*.pt')): new += torch.load(f)
assert [r['id'] for r in old] == [r['id'] for r in new]
worst = {}
for a, b in zip(old, new):
    for k in ['last_text', 'last_task', 'tok_logit', 'tok_logit_d', 'nll', 'roles']:
        if k in a:
            worst[k] = max(worst.get(k, 0.0), float((a[k].float() - b[k].float()).abs().max()))
    if 'kad' in a and a['kad'] == a['kad']:
        worst['kad'] = max(worst.get('kad', 0.0), abs(a['kad'] - b['kad']))
rel = {k: float((torch.cat([(a[k].float() - b[k].float()).abs().flatten() for a, b in zip(old, new)]).max()) /
             torch.cat([a[k].float().abs().flatten() for a in old]).max()) for k in ['last_text', 'tok_logit', 'nll']}
from eval_lib import window_max
import numpy as np
P = torch.load(PF); c = 0
s_old = [window_max(r['tok_logit'][:, 3 if M != 'qwen3b' else 4, c].float().numpy(), 8) for r in old]
s_new = [window_max(r['tok_logit'][:, 3 if M != 'qwen3b' else 4, c].float().numpy(), 8) for r in new]
print(M, S, 'max abs diff over', N, 'items:', json.dumps(worst), 'rel:', json.dumps(rel),
      'SMP doc scores old/new:', [round(x, 3) for x in s_old], [round(x, 3) for x in s_new])
sys.exit(1 if any(v > 0 for v in worst.values()) else 0)
