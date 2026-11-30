"""Rennervate stage 3: score a set with the 5 trained detectors (one output file per seed).
Evaluation follows the official end-to-end path (llm_app.chat_with_detector -> e2e_evaluate): rounds are trimmed to
m = 32 but NOT zero-padded (if the response has 0 rounds, i.e. EOS first, we fall back to 32 zero rounds as the
official evaluation data loader does).  Labels are never read here.  Usage: rn_score.py --sets <set> [<set> ...]"""
import argparse, os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_common import *  # noqa
from rn_lib import *  # noqa

CKPT_DIR = ROOT / 'cache_r3/rn_ckpt'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1, help='score items with index %% nparts == part (merged by rn_merge.py)')
    a = ap.parse_args()
    tok, model = load_lm()
    eos = {tok.convert_tokens_to_ids(s) for s in EOS_STRINGS}
    dets = {}
    for s in a.seeds:
        ck = torch.load(CKPT_DIR / f'rn_s{s}.pt')
        d = DetectorV2(d_hidden=ck['hp']['d_hidden'], dropout=ck['hp']['dropout'], num_blocks=ck['hp']['num_blocks']).cuda()
        d.load_state_dict(ck['state']); d.eval(); dets[s] = (d, ck['best_step'])
    for set_name in a.sets:
        items = load_items(set_name)
        if a.limit:
            items = items[:a.limit]
        if a.nparts > 1:
            items = [it for j, it in enumerate(items) if j % a.nparts == a.part]
        R = {s: dict(score=[], rt=[], dec=[], run=[]) for s in a.seeds}
        ids, skipped, nR_list, t_feat = [], [], [], []
        # resumable (16:58): partial results are saved every 100 items, so a CUDA OOM on the shared GPUs loses little work
        PART = ROOT / f'cache_r3/rn_partial/{set_name}_{"-".join(map(str, a.seeds))}_{a.limit}_{a.part}of{a.nparts}.pkl'
        PART.parent.mkdir(parents=True, exist_ok=True)
        if PART.exists():
            import pickle as _pk
            R, ids, skipped, nR_list, t_feat = _pk.load(open(PART, 'rb'))
            print('resume', set_name, len(ids) + len(skipped), flush=True)
        done_ids = set(ids) | set(skipped)
        for n, it in enumerate(items):
            if it['id'] in done_ids:
                continue
            if n % 100 == 0 and n:
                import pickle as _pk
                _pk.dump((R, ids, skipped, nR_list, t_feat), open(str(PART) + '.tmp', 'wb')); os.replace(str(PART) + '.tmp', PART)
            if skip_item(tok, it):
                skipped.append(it['id']); continue
            torch.cuda.synchronize(); t0 = time.time()
            Fe, idx, offs, d0 = attn_features(tok, model, it['task'], it['data'], eos)
            torch.cuda.synchronize(); tf = time.time() - t0
            nR = Fe.shape[0]
            if nR == 0:
                Fe = torch.zeros(M_RESP, N_LAYERS, N_HEADS, len(idx), device='cuda', dtype=torch.bfloat16)
            ids.append(it['id']); nR_list.append(int(nR)); t_feat.append(tf)
            for s, (d, _) in dets.items():
                t1 = time.time()
                lg = detector_logits(d, Fe)
                dec, run, sc = identifier(lg[:, 0])
                torch.cuda.synchronize()
                r = R[s]; r['score'].append(sc); r['dec'].append(dec); r['run'].append(run); r['rt'].append(tf + time.time() - t1)
            del Fe
            if n % 200 == 0:
                print(set_name, n, len(items), f'nR={nR} t={tf:.2f}s', flush=True)
        tag = set_name + (f'_limit{a.limit}' if a.limit else '') + (f'_part{a.part}of{a.nparts}' if a.nparts > 1 else '')
        for s, (d, best_step) in dets.items():
            cfg = dict(model=HF_ID, dtype='bfloat16', attn='eager', prompt='official LLM_query_template in one user turn',
                       decoding='greedy', m_resp=M_RESP, detector='DetectorV2 (official)', best_step=best_step,
                       identifier='mean filter k=5 on class-0 cosine logit, injected if <=0, max run > 5',
                       score='max_run + (1 - min filtered class-0 logit)/2.0001', train='synth_train 80% pairs (brief)',
                       max_data_tokens=MAX_DATA_TOKENS)
            r = R[s]
            write_scores('rennervate', tag, ids, r['score'], s, cfg, r['rt'], skipped,
                         extra=dict(official_decision=r['dec'], max_run=r['run'], n_rounds=nR_list,
                                    feature_time_s=t_feat))
