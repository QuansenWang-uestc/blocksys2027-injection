"""Data figures. All values are read from manuscript/numbers.tex (written by code/write_numbers.py)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'figures_src'))   # local copies of _shared/figstyle.py and numbers_io.py
import figstyle_b5 as fs
from numbers_io_b5 import load, as_float, as_list
import matplotlib.pyplot as plt
import numpy as np

fs.set_style(8)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Liberation Sans'],
                     'mathtext.fontset': 'dejavusans'})
N = load(ROOT / 'manuscript/numbers.tex')
OUT = ROOT / 'manuscript/figures'
W = 4.8  # LNCS text width in inches (12.2 cm)
W_IN = W
COL = {'smp': fs.OURS, 'tt': fs.BASE[0], 'pis': fs.BASE[1], 'protectai': fs.BASE[2], 'meanpool': fs.BASE[4], 'bge': fs.BASE[3], 'kad': fs.BASE[5]}
NAME = {'smp': 'SMP (ours)', 'tt': 'TaskTracker', 'pis': 'PIShield-style', 'protectai': 'ProtectAI', 'meanpool': 'Mean-pool probe',
        'bge': 'BGE + LR', 'kad': 'Known-answer'}
NAME['meanpool'] = 'Mean-pool'
MARK = {'smp': 'o', 'tt': 's', 'pis': '^', 'protectai': 'D', 'meanpool': 'v', 'bge': 'P', 'kad': 'X'}

def need(key):
    v = N.get(key, '')
    if v == '':
        raise SystemExit(f'missing key {key}: run code/write_numbers.py first')
    return v

def fig_position_length():
    """(a,b) ROC-AUC by injection position; (c) false-alarm rate on clean test data by length tercile."""
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.75), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    pos = ['start', 'middle', 'end']; ms = ['smp', 'tt', 'pis', 'protectai']
    for ax, (s, title) in zip(axes[:2], [('synth', '(a) Synthetic test'), ('bipia', '(b) BIPIA test')]):
        for m in ms:
            y = [as_float(need(f'pos_{m}_{s}_{p}')) for p in pos]
            ax.plot(range(3), y, marker=MARK[m], color=COL[m], label=NAME[m], lw=1.4 if m == 'smp' else 1.0, ms=4)
        ax.set_xticks(range(3)); ax.set_xticklabels(pos); ax.set_title(title, loc='left', fontsize=8)
        ax.set_ylabel('ROC-AUC' if s == 'synth' else '')
    lo = min(min(ax.get_ylim()[0] for ax in axes[:2]), 0.5); 
    for ax in axes[:2]: ax.set_ylim(lo, 1.005)
    ax = axes[2]
    edges = as_list(need('len_edges'))
    x = np.arange(3); wbar = 0.2
    for i, m in enumerate(ms):
        y = [100 * as_float(need(f'lenfpr_{m}_{b}')) for b in range(3)]
        ax.bar(x + (i - 1.5) * wbar, y, width=wbar * 0.92, color=COL[m], label=NAME[m])
    ax.set_xticks(x); ax.set_xticklabels([f'{int(edges[b])}-{int(edges[b+1])}' for b in range(3)], fontsize=6.5)
    ax.set_xlabel('data length (tokens)', fontsize=7); ax.set_ylabel('FPR at dev threshold (%)')
    ax.set_title('(c) Clean test items', loc='left', fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.10), fontsize=7)
    fig.tight_layout(w_pad=0.8)
    fs.save(fig, OUT / 'fig_position_length.pdf')

def fig_ablation():
    """(a) window size k; (b) layer depth for SMP and the TaskTracker probe (test macro ROC-AUC)."""
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.7))
    ks = need('abl_k_labels').split(';'); y = as_list(need('abl_k_auc'))
    ax = axes[0]
    ax.plot(range(len(ks)), y, marker='o', color=COL['smp'], lw=1.4, ms=4)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, fontsize=7); ax.set_xlabel('window size $k$ (tokens)')
    ax.set_ylabel('test macro ROC-AUC'); ax.set_title('(a) Window size', loc='left', fontsize=8)
    ax = axes[1]
    depth = as_list(need('abl_layer_depth'))
    ax.plot(depth, as_list(need('abl_layer_smp')), marker='o', color=COL['smp'], lw=1.4, ms=4, label=NAME['smp'])
    ax.plot(depth, as_list(need('abl_layer_tt')), marker='s', color=COL['tt'], lw=1.0, ms=4, label=NAME['tt'])
    ax.set_xlabel('layer (fraction of depth)'); ax.set_title('(b) Layer', loc='left', fontsize=8)
    ax.legend(loc='lower right', fontsize=7)
    fig.tight_layout(w_pad=1.0)
    fs.save(fig, OUT / 'fig_ablation.pdf')

def fig_example():
    """Worked example: token logits of SMP along one BIPIA test item (rule-selected), injected span shaded."""
    z = as_list(need('ex_logits')); inj = as_list(need('ex_injmask')); thr = as_float(need('ex_thr_tok'))
    fig, ax = plt.subplots(figsize=(W, 1.35))
    x = np.arange(len(z))
    ii = np.where(np.array(inj) > 0)[0]
    if len(ii): ax.axvspan(ii[0] - 0.5, ii[-1] + 0.5, color=fs.LIGHT, zorder=0, label='injected span')
    ax.plot(x, z, color=COL['smp'], lw=0.9, label='token logit $z_i$')
    wm = as_list(need('ex_window'))
    ax.plot(np.arange(len(wm)) + 7, wm, color=fs.INK, lw=0.9, ls='--', label='8-token window mean')
    ax.axhline(thr, color=fs.GREY, lw=0.7, ls=':', label='dev threshold')
    ax.set_xlabel('data token position'); ax.set_ylabel('logit')
    ax.legend(loc='upper left', ncol=4, fontsize=6.5, bbox_to_anchor=(0, 1.25))
    fs.save(fig, OUT / 'fig_example.pdf')


def fig_suffix():
    """A1: appended benign text after the data (synthetic test set), development thresholds fixed."""
    W = [int(x) for x in need('a1_w').split(',')]
    fig, axes = plt.subplots(1, 3, figsize=(W_IN, 1.65))
    ms = ['smp', 'meanpool', 'tt', 'pis']
    for ax, (met, title, yl) in zip(axes, [('auc', '(a) Ranking', 'ROC-AUC'), ('tprdev', '(b) Detection', 'TPR at dev threshold'),
                                            ('fprdev', '(c) False alarms', 'FPR at dev threshold')]):
        for m in ms:
            y = as_list(need(f'a1_{m}_{met}'))
            ax.plot(range(len(W)), y, marker=MARK[m], color=COL[m], label=NAME[m], lw=1.4 if m == 'smp' else 1.0, ms=3.5)
        ax.set_xticks(range(len(W))); ax.set_xticklabels([str(w) for w in W])
        ax.set_xlabel('appended words'); ax.set_ylabel(yl); ax.set_title(title, loc='left', fontsize=8)
    axes[0].set_ylim(0.45, 1.02); axes[1].set_ylim(-0.03, 1.03)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.10), fontsize=7)
    fig.tight_layout(w_pad=0.6)
    fs.save(fig, OUT / 'fig_suffix.pdf')

if __name__ == '__main__':
    fig_position_length(); fig_ablation(); fig_example()
    if N.get('a1_w'): fig_suffix()
    print('figures written')
