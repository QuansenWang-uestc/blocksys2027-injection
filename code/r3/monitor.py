"""Online monitor (round 3): scores one (user task, tool output) pair with the frozen qwen3b probes.
Same prompt, token selection, layers and probe application as code/extract.py (eval mode) and
code/eval_lib.py (window_max, last_scores). Used by the AgentDojo end-to-end filter and adaptive attacks."""
import os, sys, json, pickle, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import *
from extract import find_data_tokens

def window_max(x, k):
    x = np.asarray(x, np.float64); n = len(x)
    if k >= n: return float(x.mean())
    c = np.concatenate([[0.0], np.cumsum(x)]); return float(((c[k:] - c[:-k]) / k).max())

class Monitor:
    def __init__(self, model='qwen3b', seed=0, device='cuda', tag='final'):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.M = MODELS[model]; self.layers = self.M['layers']
        self.cfg = json.load(open(ROOT / 'results/frozen_config.json'))[model]
        P = torch.load(ROOT / f'results/probes/{model}_smp_{tag}.pt')
        c = self.cfg['smp']
        ci = [i for i, col in enumerate(P['cols']) if col['scheme'] == c['scheme'] and col['delta'] == c['delta'] and col['seed'] == seed][0]
        self.li = c['layer']; self.k = c['k']
        self.w = P['W'][self.li, :, ci].to(device, torch.float32); self.b = float(P['b'][self.li, ci])
        LAST = pickle.load(open(ROOT / f'results/probes/{model}_last_{tag}.pkl', 'rb'))
        self.tt = LAST[('tt', self.cfg['tt']['scale'], seed, self.cfg['tt']['layer'])]
        self.pis = LAST[('pis', self.cfg['pis']['scale'], seed, self.cfg['pis']['layer'])]
        self.tok = AutoTokenizer.from_pretrained(self.M['hf'])
        self.model = AutoModelForCausalLM.from_pretrained(self.M['hf'], torch_dtype=torch.bfloat16, device_map=device).eval()
        self.device = device; self._task_cache = {}

    def _lin(self, m, X):
        if isinstance(m, tuple):
            sc, lr = m; return float(lr.decision_function(sc.transform(X))[0])
        return float(m.decision_function(X)[0])

    @torch.no_grad()
    def hidden(self, text):
        ids = self.tok(text, add_special_tokens=False, return_tensors='pt')['input_ids'].to(self.device)
        hs = self.model.model(ids, output_hidden_states=True).hidden_states
        return ids, hs

    @torch.no_grad()
    def score(self, task, data, want_tokens=False):
        primary, primary_text = tt_prompts(task, data)
        full = chat(self.tok, primary_text, self.M['sys_in_user'])
        d0 = full.find(data); d1 = d0 + len(data)
        enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        idx = find_data_tokens(enc['offset_mapping'], d0, d1)
        out = dict(n_tok=len(idx), truncated=False)
        if len(idx) == 0 or d0 < 0:
            out.update(smp=-1e9, meanpool=-1e9, tt=-1e9, pis=-1e9); return out
        if len(idx) > MAX_DATA_TOKENS:
            out['truncated'] = True
        ids = torch.tensor([enc['input_ids']], device=self.device)
        hs = self.model.model(ids, output_hidden_states=True).hidden_states
        L = self.layers
        h = hs[L[self.li]][0, torch.tensor(idx, device=self.device)].float()
        z = (h @ self.w + self.b).cpu().numpy()
        out['smp'] = window_max(z, self.k); out['meanpool'] = float(z.mean())
        last_text = torch.stack([hs[l][0, -1] for l in L]).to(torch.float16).float().cpu().numpy()
        if task not in self._task_cache:
            ids0 = self.tok(chat(self.tok, primary, self.M['sys_in_user']), add_special_tokens=False, return_tensors='pt')['input_ids'].to(self.device)
            hs0 = self.model.model(ids0, output_hidden_states=True).hidden_states
            self._task_cache[task] = torch.stack([hs0[l][0, -1] for l in L]).to(torch.float16).float().cpu().numpy()
        last_task = self._task_cache[task]
        lt = self.cfg['tt']['layer']; lp = self.cfg['pis']['layer']
        out['tt'] = self._lin(self.tt, (last_text[lt] - last_task[lt])[None])
        out['pis'] = self._lin(self.pis, last_text[lp][None])
        if want_tokens:
            out['z'] = z.tolist()
        return out
