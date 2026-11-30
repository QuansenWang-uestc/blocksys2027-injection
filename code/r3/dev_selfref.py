"""Round 3 dev iteration: self-referenced span scores from cached token logits (all old sets are dev data now)."""
import sys, os, json, pickle, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import *
from eval_lib import load_eval, auc, thr_at_fpr
MODEL = 'qwen3b'; PF = str(ROOT / f'results/probes/{MODEL}_smp_final.pt')
P = torch.load(PF); COLS = P['cols']; FZ = json.load(open(ROOT / 'results/frozen_config.json'))[MODEL]['smp']
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ci = [i for i, c in enumerate(COLS) if c['scheme'] == FZ['scheme'] and c['delta'] == FZ['delta'] and c['seed'] == SEED][0]
li = FZ['layer']
out = {}
for s in ['synth_val', 'bipia_dev', 'synth_test', 'bipia_test', 'agentdojo', 'injecagent_test']:
    meta = {x['id']: x for x in load_set(s)}
    recs = load_eval(MODEL, s, PF)
    rows = []
    for r in recs:
        if r.get('skipped'): continue
        m = meta[r['id']]
        g = 'bipia_' + m['subset'] if m['source'] == 'bipia' else m['source']
        if s.startswith('synth'): g = s
        if s == 'bipia_dev': g = 'dev_' + g
        rows.append((g, r['label'], r['tok_logit'][:, li, ci].float().numpy(), m.get('suite', ''), r['tok_logit'][:, :, ci].float().numpy()))
    out[s] = rows
    print(s, len(rows), flush=True)
pickle.dump(out, open(f'/tmp/claude-0/-workspace-home-zyc-auto/708f204c-bdd1-4e0f-93fd-dc0cf8b97c07/scratchpad/b5_toklogits_s{SEED}.pkl', 'wb'))
