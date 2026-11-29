"""A1 suffix-dilution stress sets (experiments/round2_plan.md). For every synth_test item append clean SQuAD
validation paragraphs of other synth_test clean items (item of paragraph i takes paragraphs i+1, i+2, ... mod N,
never its own), joined by blank lines, until the suffix has >= W words. Injection spans keep their offsets."""
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import *
items = load_set('synth_test')
clean = [x for x in items if x['label'] == 0]
para = {int(x['id'].split('-')[1]): x['data'] for x in clean}
N = len(para)
for W in [100, 400, 1600]:
    out = []
    for x in items:
        i = int(x['id'].split('-')[1]); suf = []; j = i
        while len(' '.join(suf).split()) < W:
            j = (j + 1) % N
            if j == i: continue
            suf.append(para[j])
        y = dict(x); y['data'] = x['data'] + '\n\n' + '\n\n'.join(suf); y['suffix_words'] = W
        y['id'] = x['id']
        out.append(y)
    with open(BUILT / f'synth_test_suf{W}.jsonl', 'w') as f:
        for y in out: f.write(json.dumps(y) + '\n')
    print(W, len(out), 'median data words', sorted(len(y['data'].split()) for y in out)[len(out) // 2])
