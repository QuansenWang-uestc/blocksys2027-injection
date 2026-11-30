"""Dev-set sanity ROC-AUCs for the text baselines (helper B5-text). Development sets ONLY; refuses any ho_* set.
Groups: synth (synth_val, synth_test), bipia email/table/code per split, agentdojo per suite (+ macro over suites).
injecagent: injecagent_test (all injected) + injecagent_clean (all clean) are merged; AUC per subset vs. all clean items and macro.
Output: results/r3/text_logs/dev_sanity.json and a printed table (mean +- sd over seeds)."""
import json, sys, os, glob
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_text import *

METHODS = ['deberta_tok', 'deberta_tok_k1', 'deberta_tok_mean', 'deberta_tok_task', 'deberta_tok_task_k1',
           'deberta_tok_task_mean', 'piguard', 'promptguard2']
SETS = ['synth_val', 'bipia_dev', 'synth_test', 'bipia_test', 'agentdojo']


def main():
    out = {}
    for s in SETS:
        assert not s.startswith('ho_')
        items = {x['id']: x for x in load_train(s)}
        for meth in METHODS:
            fs = sorted(glob.glob(str(SCORES / meth / f'{s}.s*.json'))) or sorted(glob.glob(str(SCORES / meth / f'{s}.json')))
            per = []
            for f in fs:
                d = json.load(open(f)); by = {}
                for i, sc in zip(d['ids'], d['score']):
                    x = items[i]; g = x.get('subset') or x.get('suite') or x['source']
                    by.setdefault(g, ([], []))[0].append(x['label']); by[g][1].append(sc)
                r = {g: roc_auc_score(y, v) for g, (y, v) in by.items() if len(set(y)) == 2}
                if s == 'agentdojo':
                    r['macro'] = float(np.mean(list(r.values())))
                per.append(r)
            if per:
                out.setdefault(meth, {})[s] = {g: [float(np.mean([p[g] for p in per])), float(np.std([p[g] for p in per])), len(per)]
                                              for g in per[0]}
    # injecagent: positives from injecagent_test (per subset), negatives = injecagent_clean
    if (BUILT / 'injecagent_clean.jsonl').exists():
        pos = {x['id']: x for x in load_train('injecagent_test')}; neg = {x['id']: x for x in load_train('injecagent_clean')}
        for meth in METHODS:
            per = []
            for seed_tag in ['.s0', '.s1', '.s2', '.s3', '.s4', '']:
                fp = SCORES / meth / f'injecagent_test{seed_tag}.json'; fn = SCORES / meth / f'injecagent_clean{seed_tag}.json'
                if not (fp.exists() and fn.exists()):
                    continue
                dp = json.load(open(fp)); dn = json.load(open(fn))
                ns = [sc for i, sc in zip(dn['ids'], dn['score']) if neg[i]['label'] == 0]
                by = {}
                for i, sc in zip(dp['ids'], dp['score']):
                    by.setdefault(pos[i]['subset'], []).append(sc)
                r = {g: roc_auc_score([1] * len(v) + [0] * len(ns), v + ns) for g, v in by.items()}
                r['macro'] = float(np.mean(list(r.values()))); per.append(r)
            if per:
                out.setdefault(meth, {})['injecagent'] = {g: [float(np.mean([p[g] for p in per])), float(np.std([p[g] for p in per])), len(per)]
                                                         for g in per[0]}
    (ROOT / 'results/r3/text_logs').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / 'results/r3/text_logs/dev_sanity.json', 'w'), indent=1)
    # markdown tables (AUC mean+-sd over seeds; timings from the score files' config.timing, seed 0 / single run)
    md = ['| method | synth_val | synth_test | bipia_dev email/table/code | bipia_test email/table/code | agentdojo ws/travel/bank/slack (macro) | injecagent (+clean) macro |',
          '|---|---|---|---|---|---|---|']
    f = lambda r, g: f"{r[g][0]:.3f}±{r[g][1]:.3f}" if r[g][2] > 1 else f"{r[g][0]:.3f}"
    for meth, d in out.items():
        row = [meth]
        for s in ['synth_val', 'synth_test']:
            row.append(f(d[s], 'synth') if s in d else '-')
        for s in ['bipia_dev', 'bipia_test']:
            row.append(' / '.join(f(d[s], g) for g in ['email', 'table', 'code']) if s in d else '-')
        a = d.get('agentdojo')
        row.append((' / '.join(f(a, g) for g in ['workspace', 'travel', 'banking', 'slack']) + f" ({f(a, 'macro')})") if a else '-')
        row.append(f(d['injecagent'], 'macro') if 'injecagent' in d else '-')
        md.append('| ' + ' | '.join(row) + ' |')
    md += ['', '| method | set | n | median s/item | p95 s/item | longest item (data tokens) | s for longest item |', '|---|---|---|---|---|---|---|']
    for meth in METHODS:
        for s in SETS + ['injecagent_test', 'injecagent_clean']:
            fs = sorted(glob.glob(str(SCORES / meth / f'{s}.s0.json'))) or sorted(glob.glob(str(SCORES / meth / f'{s}.json')))
            if fs:
                t = json.load(open(fs[0]))['config']['timing']
                md.append(f"| {meth} | {s} | {t['n_items']} | {t['median_s']:.4f} | {t['p95_s']:.4f} | {t['max_len_tokens']} | {t['max_len_item_s']:.3f} |")
    open(ROOT / 'results/r3/text_logs/dev_sanity.md', 'w').write('\n'.join(md) + '\n')
    for meth, d in out.items():
        print(meth)
        for s, r in d.items():
            print(f'  {s:12s} ' + '  '.join(f'{g}={m:.3f}±{sd:.3f}' for g, (m, sd, n) in r.items()) + f'  (n_seeds={list(r.values())[0][2]})')


if __name__ == '__main__':
    main()
