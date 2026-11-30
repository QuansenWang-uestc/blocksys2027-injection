"""Smoke test: feature shapes/timing for a few items of a dev set (no labels/metrics printed)."""
import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_common import *  # noqa
from rn_lib import *  # noqa
tok, model = load_lm()
eos = {tok.convert_tokens_to_ids(s) for s in EOS_STRINGS}
for name in ['synth_train', 'agentdojo']:
    items = load_set(name)[:6]
    for it in items:
        t0 = time.time()
        Fe, idx, offs, d0 = attn_features(tok, model, it['task'], it['data'], eos)
        torch.cuda.synchronize()
        print(name, it['id'], tuple(Fe.shape), f'{time.time() - t0:.2f}s', 'mem', torch.cuda.max_memory_allocated() // 2**20, 'MB',
              'row-sum check', float(Fe.float().sum(-1).mean()), flush=True)
d = DetectorV2().cuda(); print('params', sum(p.numel() for p in d.parameters()))
print(detector_logits(d.eval(), Fe)[:3])
