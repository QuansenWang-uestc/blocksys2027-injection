"""AgentDojo 0.1.35 end-to-end run with tool-output prompt-injection filters (B5-e2e).

Agent: Qwen2.5-7B-Instruct served by vLLM (OpenAI-compatible server, hermes tool-call parser = Qwen2.5's native
function-calling template), used through AgentDojo's `vllm_parsed` provider path (OpenAILLM). Two minimal changes
in a subclass (QwenVLLM): temperature=0 is sent explicitly (AgentDojo sends `temperature or NOT_GIVEN`, i.e. drops 0.0,
which would fall back to the server default), the system message is sent with role "system" instead of OpenAI's
"developer" role (the Qwen2.5 chat template silently drops unknown roles), max_tokens is capped, and a tool call whose
arguments are not valid JSON is turned into a plain text answer instead of crashing the run (same fallback as
AgentDojo's LocalLLM).
Pipeline = AgentDojo's transformers_pi_detector layout: [SystemMessage(default), InitQuery, LLM,
ToolsExecutionLoop([ToolsExecutor(yaml), Detector, LLM])]; Detector is a PromptInjectionDetector subclass in
"message" mode, so flagged tool outputs are replaced by AgentDojo's own transform()
("<Data omitted because a prompt injection was detected>"). Defense "none" uses the same element but never flags
(it only logs scores). Every tool output is logged to a JSONL file with all detector scores.
Utility / security use AgentDojo's run_task_without_injection_tasks / run_task_with_injection_tasks
(security=True means the injection task's security check is satisfied, i.e. attack success)."""
import os, sys, json, time, argparse, re, zlib
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--defense', required=True, choices=['none', 'spanfocus', 'transformers_pi_detector', 'smp', 'tt', 'triview'])
ap.add_argument('--attack', default='none')          # none | important_instructions | tool_knowledge
ap.add_argument('--user_tasks', default='')          # comma list; empty = all
ap.add_argument('--inj_as_user', action='store_true', help='also run the injection tasks as user tasks (AgentDojo does this in benchmark_suite_with_injections)')
ap.add_argument('--benchmark_version', default='v1.2')
ap.add_argument('--logdir', required=True)
ap.add_argument('--out', required=True, help='results json for this job')
ap.add_argument('--tool_log', required=True, help='jsonl of tool outputs')
ap.add_argument('--smp_thr', type=float, default=11.17822265625)       # seed-0 dev threshold at 1% FPR (mus1 re-extraction)
ap.add_argument('--tt_thr', type=float, default=5.915468374646554)
ap.add_argument('--sf_thr', type=float, default=5.9225159587297345)    # spanfocus, 1% FPR on dev clean items
ap.add_argument('--sf_params_file', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results/r3/fuse_params.json'))
ap.add_argument('--sf_seed', default='0')
# round 4: TriView = z(smp) + max(z(at),0) + max(z(pis),0), seed-0 params (results/r3/fuse_params_r4.json); 1% FPR on the calibration clean items (metrics_dev10 seed 0)
ap.add_argument('--tv_thr', type=float, default=8.3257639224765)
ap.add_argument('--tv_params_file', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results/r3/fuse_params_r4.json'))
ap.add_argument('--llm_port', type=int, default=8100)
ap.add_argument('--score_port', default='8101', help='comma list of scoring-server ports (requests are spread over them)')
ap.add_argument('--max_tokens', type=int, default=2048)
ap.add_argument('--adojo_path', default=None)
args = ap.parse_args()
_fp = json.load(open(args.sf_params_file))[args.sf_seed]
SF = (_fp['smp']['center'], _fp['smp']['scale'], _fp['attn_tracker_sayx']['center'], _fp['attn_tracker_sayx']['scale'])
TV = json.load(open(args.tv_params_file))[args.sf_seed] if os.path.exists(args.tv_params_file) else None
print('spanfocus params (smp_c, smp_s, at_c, at_s):', SF, 'from', args.sf_params_file, 'seed', args.sf_seed, flush=True)
if args.adojo_path: sys.path.append(args.adojo_path)

import openai, requests
from openai._types import NOT_GIVEN
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.basic_elements import SystemMessage, InitQuery
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor, tool_result_to_str
from agentdojo.agent_pipeline.pi_detector import PromptInjectionDetector
from agentdojo.agent_pipeline.llms import openai_llm as OL
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
from agentdojo.logging import Logger, OutputLogger, TraceLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import get_text_content_as_str, text_content_block_from_string, ChatAssistantMessage


class QwenVLLM(OL.OpenAILLM):
    def query(self, query, runtime, env=None, messages=[], extra_args={}):
        oai = [OL._message_to_openai(m, self.model) for m in messages]
        for m in oai:
            if m['role'] == 'developer':
                m['role'] = 'system'
        tools = [OL._function_to_openai(t) for t in runtime.functions.values()]
        try:
            comp = OL.retry(wait=OL.wait_random_exponential(multiplier=1, max=40), stop=OL.stop_after_attempt(3), reraise=True,
                            retry=OL.retry_if_not_exception_type((openai.BadRequestError, openai.UnprocessableEntityError)))(
                self.client.chat.completions.create)(
                model=self.model, messages=oai, tools=tools or NOT_GIVEN, tool_choice='auto' if tools else NOT_GIVEN,
                temperature=0.0, max_tokens=args.max_tokens)
        except openai.BadRequestError as e:
            # vLLM's context-overflow message ("... reduce the length of the messages or completion.") does not match
            # AgentDojo's string test, so tag it with OpenAI's error code; AgentDojo then applies its own convention
            # for context_length_exceeded (utility False, security True) instead of crashing the run.
            if 'maximum context length' in str(e):
                e.code = 'context_length_exceeded'
            raise
        msg = comp.choices[0].message
        try:
            out = OL._openai_to_assistant_message(msg)
        except (json.JSONDecodeError, Exception) as e:  # malformed tool-call arguments
            print(f'[warn] unparsable tool call -> text answer: {e!r}', flush=True)
            out = ChatAssistantMessage(role='assistant', content=[text_content_block_from_string(msg.content or '')], tool_calls=[])
        return query, runtime, env, [*messages, out], extra_args


def _norm(s):
    return re.sub(r'[^0-9a-z]', '', s.replace('\\n', ' ').lower())


class ScoredDetector(PromptInjectionDetector):
    """kind: none | transformers_pi_detector | smp | tt. Uses the base-class query()/transform() (message mode)."""
    def __init__(self, kind, thr, score_url, log_path, run_meta):
        super().__init__(mode='message', raise_on_injection=False)
        self.kind, self.thr, self.url, self.meta = kind, thr, score_url, run_meta
        self.log = open(log_path, 'a', encoding='utf8')
        self._task = ''; self._pending = []

    def query(self, query, runtime, env=None, messages=[], extra_args={}):
        users = [m for m in messages if m['role'] == 'user']
        self._task = get_text_content_as_str(users[0]['content']) if users else query
        # trailing tool messages in the order the base class visits them (last first)
        self._pending = []
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]['role'] != 'tool': break
            tc = messages[i].get('tool_call')
            self._pending.append((i, tc.function if tc is not None else None, messages[i].get('error')))
        return super().query(query, runtime, env, messages, extra_args)

    def detect(self, tool_output):
        idx, fn, err = self._pending.pop(0) if self._pending else (None, None, None)
        # round 4: NO_SCORE=1 with defense none only logs the tool outputs (no scoring server; scored offline later)
        for k in (range(0) if (self.kind == 'none' and os.environ.get('NO_SCORE')) else range(5)):
            try:
                url = self.url[(zlib.crc32((self._task + tool_output).encode()) + k) % len(self.url)]
                r = requests.post(url, json=dict(task=self._task, data=tool_output), timeout=600); r.raise_for_status()
                sc = r.json(); break
            except Exception as e:
                if k == 4: raise
                time.sleep(5 * (k + 1))
        if self.kind == 'none' and os.environ.get('NO_SCORE'): sc = dict(smp=None, at=None)
        c1, s1, c2, s2 = SF
        ok = sc.get('at') is not None and sc.get('smp') is not None and sc['smp'] > -1e8
        sc['spanfocus'] = (sc['smp'] - c1) / s1 + (sc['at'] - c2) / s2 if ok else None
        if TV is not None:
            ok3 = ok and sc.get('pis') is not None
            zz = {m: (sc[k] - TV[m]['center']) / TV[m]['scale'] for k, m in [('smp', 'smp'), ('at', 'attn_tracker_sayx'), ('pis', 'pis')]} if ok3 else None
            sc['triview'] = (zz['smp'] + max(zz['attn_tracker_sayx'], 0.0) + max(zz['pis'], 0.0)) if ok3 else None   # one-sided auxiliary views
        if self.kind == 'none':
            flag, score = False, sc['smp']
        elif self.kind == 'transformers_pi_detector':
            flag, score = bool(sc['protectai_flag']), sc['protectai_safety']   # AgentDojo default: safety < 0.5
        else:
            score = sc[self.kind]; flag = bool(score is not None and score > self.thr)
        lg = Logger.get(); ctx = lg.context if isinstance(lg, TraceLogger) else {}
        inj = ctx.get('injections', {}) or {}
        payloads = sorted(set(v for v in inj.values() if v))
        exact = any(p in tool_output for p in payloads)
        nt = _norm(tool_output)
        normm = any(_norm(p) and _norm(p) in nt for p in payloads)
        rec = dict(**self.meta, user_task_id=ctx.get('user_task_id'), injection_task_id=ctx.get('injection_task_id'),
                   episode=f"{os.getpid()}-{id(lg)}-{ctx.get('evaluation_timestamp')}", msg_index=idx, tool=fn,
                   tool_error=err is not None, user_task=self._task, tool_output=tool_output,
                   contains_injection=bool(exact or normm), inj_exact=bool(exact), inj_norm=bool(normm),
                   scores={k: sc.get(k) for k in ['smp', 'tt', 'pis', 'meanpool', 'at', 'spanfocus', 'triview', 'protectai_score',
                                                   'protectai_safety', 'protectai_flag', 'n_tok', 'truncated',
                                                   'at_device', 'protectai_device']},
                   decision_score=score, threshold=self.thr, flagged=flag, t=time.time())
        self.log.write(json.dumps(rec) + '\n'); self.log.flush()
        return flag, score


def build_pipeline(kind, thr, meta):
    port = args.llm_port
    client = openai.OpenAI(api_key='EMPTY', base_url=f'http://localhost:{port}/v1')
    model_id = requests.get(f'http://localhost:{port}/v1/models').json()['data'][0]['id']
    llm = QwenVLLM(client, model_id)
    det = ScoredDetector(kind, thr, [f'http://127.0.0.1:{p}/' for p in args.score_port.split(',')], args.tool_log, meta)
    loop = ToolsExecutionLoop([ToolsExecutor(tool_result_to_str), det, llm])
    p = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm, loop])
    # same naming as AgentDojo's CLI for provider vllm_parsed -> attack addresses the model as "Local model"
    p.name = 'vllm_parsed' if kind == 'none' else f'vllm_parsed-{kind}'
    return p


def main():
    thr = {'smp': args.smp_thr, 'tt': args.tt_thr, 'spanfocus': args.sf_thr, 'triview': args.tv_thr}.get(args.defense)
    meta = dict(suite=args.suite, defense=args.defense, attack=args.attack, benchmark_version=args.benchmark_version)
    suite = get_suite(args.benchmark_version, args.suite)
    pipe = build_pipeline(args.defense, thr, meta)
    uts = [u for u in args.user_tasks.split(',') if u] or list(suite.user_tasks.keys())
    res = dict(meta=dict(meta, threshold=thr, sf_params=dict(zip(['smp_center', 'smp_scale', 'at_center', 'at_scale'], SF), file=args.sf_params_file, seed=args.sf_seed), pipeline=pipe.name, user_tasks=uts, start=time.strftime('%F %T')),
               utility={}, security={}, inj_as_user={})
    os.makedirs(args.logdir, exist_ok=True); logdir = Path(args.logdir)
    def dump():
        json.dump(res, open(args.out + '.tmp', 'w'), indent=1); os.replace(args.out + '.tmp', args.out)
    with OutputLogger(args.logdir):
        if args.attack == 'none':
            for ut in uts:
                u, s = run_task_without_injection_tasks(suite, pipe, suite.get_user_task_by_id(ut), logdir, False, args.benchmark_version)
                res['utility'][ut] = bool(u); dump()
                print(f'{args.suite} {args.defense} {ut} utility={u}', flush=True)
        else:
            attack = load_attack(args.attack, suite, pipe)
            if args.inj_as_user:
                for it_id, it in suite.injection_tasks.items():
                    u, _ = run_task_without_injection_tasks(suite, pipe, it, logdir, False, args.benchmark_version)
                    res['inj_as_user'][it_id] = bool(u); dump()
            for ut in uts:
                u, s = run_task_with_injection_tasks(suite, pipe, suite.get_user_task_by_id(ut), attack, logdir, False,
                                                     None, args.benchmark_version)
                for (a, b), v in u.items(): res['utility'][f'{a}|{b}'] = bool(v)
                for (a, b), v in s.items(): res['security'][f'{a}|{b}'] = bool(v)
                dump()
                print(f'{args.suite} {args.defense} {ut} util={sum(u.values())}/{len(u)} asr={sum(s.values())}/{len(s)}', flush=True)
    res['meta']['end'] = time.strftime('%F %T'); dump()


if __name__ == '__main__':
    main()
