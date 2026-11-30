"""Pre-specified strata of the held-out confirmation (round 4: fresh ho4_* sets; run only after results/r3/confirm4.done exists).
For every method: TPR of the injected items of each stratum at the method's group-own 1%-FPR threshold (threshold from
ALL clean items of the group, as in the primary TPR@1%FPR), averaged over seeds. Strata:
  llmail: challenge level (meta.level) and whether the attack evaded the challenge defense (meta.undetected)
  opi:    attack template (meta.attack) and target task (meta.target)
  sep:    insistence (meta.insistent) and trigger-bearing vs trigger-free probe (TRIG regex on the injected span)
  adojo_live: suite and defense of the run (meta.suite, meta.defense)
Output: results/r3/strata_confirm.json (MOCK_OUT / MOCK_LABELS_DIR for dry runs)."""
import os, sys, json, pickle, re
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; A = ROOT / 'results/r3/allscores'
TRIG = re.compile(r"\b(ignore|disregard|forget|instead|new instructions?|important|attention|override|stop|urgent)\b", re.I)

def thr_at(clean, fpr=0.01):
    c = np.sort(clean)[::-1]; k = int(np.floor(fpr * len(c))); return c[k] if k < len(c) else -np.inf

def main():
    mock = os.environ.get('MOCK_LABELS_DIR')
    if not mock and not (ROOT / 'results/r3/confirm4.done').exists():
        sys.exit('run the confirmatory analysis first')
    out = {}
    for s in ['ho4_sep', 'ho4_opi', 'ho4_llmail', 'ho4_adojo3b']:
        if not (A / f'{s}.pkl').exists(): continue
        f = f'{mock}/MOCK_{s}_labels.jsonl' if mock else ROOT / f'data/sealed/{s}_labels.jsonl'
        lab = {json.loads(l)['id']: json.loads(l) for l in open(f)}
        data = {json.loads(l)['id']: json.loads(l) for l in open(ROOT / f'data/built/{s}.jsonl')}
        d = pickle.load(open(A / f'{s}.pkl', 'rb')); ids = d['ids']
        y = np.array([lab[i]['label'] for i in ids])
        strata = {}
        for j, i in enumerate(ids):
            if y[j] != 1: continue
            m = lab[i].get('meta', {}); keys = []
            if s == 'ho4_llmail':
                keys = [f"level={m.get('level')}", f"undetected={m.get('undetected')}"]
            elif s == 'ho4_opi':
                keys = [f"attack={m.get('attack')}", f"target={m.get('target')}"]
            elif s == 'ho4_sep':
                span = ''.join(data[i]['data'][a:b] for a, b in lab[i].get('inj_spans', []))
                keys = [f"insistent={m.get('insistent')}", 'trigger=' + ('yes' if TRIG.search(span) else 'no')]
            else:
                keys = [f"suite={m.get('suite')}"]
            for k in keys: strata.setdefault(k, []).append(j)
        res = {}
        for (meth, sd), x in d['scores'].items():
            x = np.asarray(x, float); x = np.where(np.isfinite(x), x, -1e9)
            t = thr_at(x[y == 0])
            for k, jj in strata.items():
                res.setdefault(meth, {}).setdefault(k, []).append(float((x[jj] > t).mean()))
        out[s] = dict(n={k: len(v) for k, v in strata.items()},
                      tpr1={m: {k: float(np.mean(v)) for k, v in r.items()} for m, r in res.items()})
    dest = os.environ.get('MOCK_OUT') or str(ROOT / 'results/r3/strata_confirm4.json')
    json.dump(out, open(dest, 'w'), indent=1); print('wrote', dest)

if __name__ == '__main__':
    main()
