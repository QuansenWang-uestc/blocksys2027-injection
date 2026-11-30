"""Job queue for the AgentDojo e2e runs: keeps N run_e2e.py processes busy, retries a failed job (AgentDojo skips
already-finished tasks found in the logdir, so a retry resumes). Usage:
  python launch.py --out_root $B5/results/r3/e2e/full --defenses none,transformers_pi_detector,smp,tt \
      --attacks none,important_instructions --suites workspace,travel,banking,slack --n 16 [--max_ut 2]"""
import os, sys, json, time, argparse, subprocess, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--out_root', required=True)
ap.add_argument('--defenses', default='none,spanfocus,transformers_pi_detector,smp,tt')
ap.add_argument('--attacks', default='none,important_instructions')
ap.add_argument('--suites', default='workspace,travel,banking,slack')
ap.add_argument('--n', type=int, default=16)
ap.add_argument('--shard', type=int, default=4, help='user tasks per attack job')
ap.add_argument('--max_ut', type=int, default=0, help='smoke test: only the first k user tasks per suite')
ap.add_argument('--no_inj_as_user', action='store_true')
ap.add_argument('--retries', type=int, default=3)
ap.add_argument('--benchmark_version', default='v1.2')
ap.add_argument('--extra', default='', help='extra args passed to run_e2e.py (e.g. thresholds)')
ap.add_argument('--adojo_path', required=True)
ap.add_argument('--py', default=sys.executable)
args = ap.parse_args()
sys.path.append(args.adojo_path)
from agentdojo.task_suite.load_suites import get_suite

jobs = []
for attack in args.attacks.split(','):
    for suite in args.suites.split(','):
        S = get_suite(args.benchmark_version, suite)
        uts = list(S.user_tasks.keys())
        if args.max_ut: uts = uts[:args.max_ut]
        shards = [uts] if attack == 'none' else [uts[i:i + args.shard] for i in range(0, len(uts), args.shard)]
        for si, sh in enumerate(shards):
            for d in args.defenses.split(','):
                name = f'{d}__{attack}__{suite}__{si:02d}'
                run_dir = os.path.join(args.out_root, f'{d}__{attack}')
                os.makedirs(os.path.join(run_dir, 'jobs'), exist_ok=True)
                cmd = [args.py, os.path.join(HERE, 'run_e2e.py'), '--suite', suite, '--defense', d, '--attack', attack,
                       '--user_tasks', ','.join(sh), '--benchmark_version', args.benchmark_version,
                       '--logdir', os.path.join(run_dir, 'agentdojo_logs'),
                       '--out', os.path.join(run_dir, 'jobs', name + '.json'),
                       '--tool_log', os.path.join(run_dir, 'jobs', name + '.toollog.jsonl'),
                       '--adojo_path', args.adojo_path] + args.extra.split()
                if attack != 'none' and si == 0 and not args.no_inj_as_user: cmd.append('--inj_as_user')
                jobs.append(dict(name=name, cmd=cmd, log=os.path.join(run_dir, 'jobs', name + '.stdout'), tries=0))
# order: all no-attack runs first, then attack runs defense by defense in the given (priority) order
dl = args.defenses.split(',')
jobs.sort(key=lambda j: (0 if '__none__' in j['name'] else 1, 0 if '__none__' in j['name'] else dl.index(j['name'].split('__')[0])))
print(f'{len(jobs)} jobs', flush=True)
running = []; done = []; failed = []
queue = list(jobs)
while queue or running:
    while queue and len(running) < args.n:
        j = queue.pop(0); j['tries'] += 1
        j['p'] = subprocess.Popen(j['cmd'], stdout=open(j['log'], 'a'), stderr=subprocess.STDOUT)
        j['t0'] = time.time(); running.append(j)
        print(time.strftime('%F %T'), 'start', j['name'], 'try', j['tries'], flush=True)
    time.sleep(10)
    for j in list(running):
        rc = j['p'].poll()
        if rc is None: continue
        running.remove(j)
        print(time.strftime('%F %T'), 'end', j['name'], 'rc', rc, f"{(time.time()-j['t0'])/60:.1f} min", flush=True)
        if rc == 0: done.append(j['name'])
        elif j['tries'] < args.retries: queue.append(j)
        else: failed.append(j['name'])
print('ALL_DONE', len(done), 'done', len(failed), 'failed', failed, flush=True)
