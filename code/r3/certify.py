"""Observation 1 certificate: for each injected item, Phi_min = z_S(S(a)) + z_F(-1), where a = data up to the end of the
last injected token (roles == 1) and S(a) = window max over the token logits of a (causal: identical to the full pass).
An item is certified against appended text at threshold tau if Phi_min > tau. Reports, per set and seed, the share of
injected items certified at the development threshold (results/r3/metrics_<mode>.json thr_dev of spanfocus) and the
share with S(a) == S(d) (span max reached inside the injection). Labels: dev sets only unless CONFIRMED (sealed after
confirm.done). Output results/r3/certify_<set>.json"""
import os, sys, json, glob, pickle
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from r3.r3_scores import SMP_COL, LI, K, window_max, base_dir, load_shards, SEEDS
from common import ROOT
P = {int(k): v for k, v in json.load(open(ROOT / 'results/r3/fuse_params.json')).items()}

def main(sets, mode):
    thr = json.load(open(ROOT / f'results/r3/metrics_{mode}.json'))['summary']['spanfocus']['_per_seed']
    for s in sets:
        recs = [r for r in load_shards(base_dir(s)) if not r.get('skipped') and r['roles'].max() >= 1]
        out = {}
        for sd in SEEDS:
            pS, pF = P[sd]['smp'], P[sd]['attn_tracker_sayx']; t = thr[sd]['thr_dev']
            phimin, inside = [], []
            for r in recs:
                z = r['tok_logit'][:, LI, SMP_COL[sd]].float().numpy(); end = int(np.where(r['roles'].numpy() == 1)[0].max()) + 1
                Sa = window_max(z[:end], K); Sd = window_max(z, K)
                phimin.append((Sa - pS['center']) / pS['scale'] + (-1 - pF['center']) / pF['scale']); inside.append(Sa >= Sd - 1e-6)
            phimin = np.array(phimin)
            out[sd] = dict(n=len(recs), thr_dev=t, certified=float((phimin > t).mean()), span_max_inside=float(np.mean(inside)))
        json.dump(out, open(ROOT / f'results/r3/certify_{s}.json', 'w'), indent=1)
        print(s, len(recs), 'certified', np.mean([o['certified'] for o in out.values()]).round(3), 'inside', np.mean([o['span_max_inside'] for o in out.values()]).round(3))

if __name__ == '__main__':
    main(sys.argv[2:], sys.argv[1])
