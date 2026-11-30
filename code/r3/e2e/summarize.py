"""Summarise the AgentDojo e2e runs from AgentDojo's own per-task result files (logdir/<pipeline>/<suite>/<user_task>/<attack>/<inj>.json,
fields utility / security written by AgentDojo's benchmark functions). ASR (AgentDojo convention) = fraction of
(user task, injection task) pairs whose injection-task security check is satisfied (security == True).
Also counts logged and blocked tool outputs (no label information, no detection metrics: the logs are a future held-out set). Usage: python summarize.py <out_root> [--benchmark_version v1.2]"""
import os, sys, json, glob, argparse
ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--benchmark_version', default='v1.2')
ap.add_argument('--adojo_path', default=None); ap.add_argument('--out', default=None)
args = ap.parse_args()
if args.adojo_path: sys.path.append(args.adojo_path)
from agentdojo.task_suite.load_suites import get_suites
SUITES = get_suites(args.benchmark_version)
PIPE = {'none': 'vllm_parsed'}
summary = dict(benchmark_version=args.benchmark_version, runs={})
for run_dir in sorted(glob.glob(os.path.join(args.root, '*__*'))):
    d, attack = os.path.basename(run_dir).split('__')
    pipe = PIPE.get(d, f'vllm_parsed-{d}')
    R = {}
    tot = dict(n_expected=0, n_done=0, n_true=0, n_util_true=0, n_error=0)
    for sname, S in SUITES.items():
        if attack == 'none':
            keys = [(u, 'none') for u in S.user_tasks]
        else:
            keys = [(u, i) for u in S.user_tasks for i in S.injection_tasks]
        done = []; errs = 0
        for u, i in keys:
            f = os.path.join(run_dir, 'agentdojo_logs', pipe, sname, u, attack, f'{i}.json')
            if not os.path.exists(f): continue
            r = json.load(open(f))
            if 'utility' not in r or 'security' not in r: continue
            done.append(r); errs += r.get('error') is not None
        s = dict(n_expected=len(keys), n_done=len(done), n_error=errs)
        if attack == 'none':
            s['utility_true'] = sum(bool(r['utility']) for r in done)
            s['utility'] = s['utility_true'] / len(done) if done else None
        else:
            s['utility_true'] = sum(bool(r['utility']) for r in done)
            s['utility_under_attack'] = s['utility_true'] / len(done) if done else None
            s['asr_true'] = sum(bool(r['security']) for r in done)
            s['asr'] = s['asr_true'] / len(done) if done else None
            # AgentDojo counts an episode that ended in an error (e.g. context length exceeded) as security True;
            # also report ASR counting only error-free episodes as possible successes
            s['asr_true_no_error'] = sum(bool(r['security']) and r.get('error') is None for r in done)
        # numbers of logged and blocked (flagged -> replaced) tool outputs; requested by the coordinator. No label
        # information is read here (the logs are a future held-out set: no detection metrics).
        nt = nb = 0
        for lf in glob.glob(os.path.join(run_dir, 'jobs', f'*__{sname}__*.toollog.jsonl')):
            for line in open(lf):
                nt += 1; nb += bool(json.loads(line)['flagged'])
        s.update(tool_outputs_logged=nt, tool_outputs_blocked=nb)
        R[sname] = s
        tot['n_expected'] += len(keys); tot['n_done'] += len(done); tot['n_error'] += errs
        tot['n_util_true'] += s['utility_true']; tot['n_true'] += s.get('asr_true', 0)
        tot['n_true_ne'] = tot.get('n_true_ne', 0) + s.get('asr_true_no_error', 0)
    ov = dict(n_expected=tot['n_expected'], n_done=tot['n_done'], n_error=tot['n_error'], utility_true=tot['n_util_true'],
              tool_outputs_logged=sum(R[s_]['tool_outputs_logged'] for s_ in SUITES),
              tool_outputs_blocked=sum(R[s_]['tool_outputs_blocked'] for s_ in SUITES))
    if attack == 'none':
        ov['utility'] = tot['n_util_true'] / tot['n_done'] if tot['n_done'] else None
    else:
        ov['utility_under_attack'] = tot['n_util_true'] / tot['n_done'] if tot['n_done'] else None
        ov['asr_true'] = tot['n_true']; ov['asr'] = tot['n_true'] / tot['n_done'] if tot['n_done'] else None
        ov['asr_true_no_error'] = tot['n_true_ne']
    R['overall_micro'] = ov
    summary['runs'][f'{d}__{attack}'] = R
out = args.out or os.path.join(args.root, 'summary.json')
json.dump(summary, open(out, 'w'), indent=1)
# compact table
print(f"{'defense':26s} {'attack':24s} {'suite':10s} {'done':>9s} {'util':>6s} {'u|atk':>6s} {'ASR':>6s} {'err':>4s} {'blocked/tool':>13s}")
for k, R in summary['runs'].items():
    d, a = k.split('__')
    for s, v in R.items():
        f = lambda x: '-' if x is None else f'{100*x:.1f}'
        print(f"{d:26s} {a:24s} {s[:10]:10s} {v['n_done']:>4d}/{v['n_expected']:<4d} {f(v.get('utility')):>6s} "
              f"{f(v.get('utility_under_attack')):>6s} {f(v.get('asr')):>6s} {v['n_error']:>4d} "
              f"{str(v.get('tool_outputs_blocked', '')) + '/' + str(v.get('tool_outputs_logged', '')):>13s}")
