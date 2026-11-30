"""Round-3 data figures. All values are read from manuscript/numbers.tex (written by code/r3/write_numbers_r3.py)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'figures_src'))
import figstyle_b5 as fs
from numbers_io_b5 import load, as_float, as_list
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as _fm
# Nimbus Sans (URW Helvetica clone, the font of the TikZ overview via helvet) converted to TrueType by fonts/otf2ttf.py
for _w in ('Regular', 'Bold'):
    _f = ROOT / f'figures_src/fonts/NimbusSans-{_w}.ttf'
    if _f.exists(): _fm.fontManager.addfont(str(_f))

fs.set_style(8)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Liberation Sans'], 'mathtext.fontset': 'dejavusans'})
N = load(ROOT / 'manuscript/numbers.tex')
OUT = ROOT / 'manuscript/figures'
W = 4.8

def need(key):
    v = N.get(key, '')
    if v == '': raise SystemExit(f'missing key {key}')
    return v

def bars(ax, labels, series, title):
    x = np.arange(len(labels)); k = len(series); wb = 0.8 / k
    for i, (name, col, vals) in enumerate(series):
        ax.bar(x + (i - (k - 1) / 2) * wb, vals, width=wb * 0.92, color=col, label=name)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.5); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1.0])
    ax.set_title(title, loc='left', fontsize=8)

def fig_complement():
    """(a) dev AgentDojo TPR@1%FPR by attack template; (b) held-out TPR@1%FPR by source."""
    have_ho = N.get('cmp_h4_triview', '') != ''
    fig, axes = plt.subplots(1, 2 if have_ho else 1, figsize=(W, 1.75), squeeze=False, gridspec_kw=dict(width_ratios=[1.25, 1] if have_ho else [1]))
    axes = axes[0]
    ser = [('Span view', fs.BASE[4], as_list(need('cmp_tpl_smp'))), ('Focus view', fs.BASE[0], as_list(need('cmp_tpl_attn_tracker_sayx'))),
           ('Summary view', fs.BASE[2], as_list(need('cmp_tpl_pis'))), ('TriView', fs.OURS, as_list(need('cmp_tpl_triview')))]
    bars(axes[0], [{'InjecAgent': 'InjecA.', 'important': 'import.'}.get(t, t) for t in need('cmp_tpl_labels').split(';')], ser, '(a) Development: AgentDojo templates')
    axes[0].set_ylabel('TPR at 1% FPR')
    for ax in axes: ax.tick_params(axis='x', labelsize=6.5)
    if have_ho:
        ser = [('Span view', fs.BASE[4], as_list(need('cmp_h4_smp'))), ('Focus view', fs.BASE[0], as_list(need('cmp_h4_atsayx'))),
               ('Summary view', fs.BASE[2], as_list(need('cmp_h4_pis'))), ('TriView', fs.OURS, as_list(need('cmp_h4_triview')))]
        bars(axes[1], need('cmp_h4_labels').split(';'), ser, '(b) Held-out sources')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.09), fontsize=7)
    fig.tight_layout(w_pad=1.0)
    fs.save(fig, OUT / 'fig_complement.pdf')

def pnum(key):
    return float(need(key).replace('\\%', '').replace('%', ''))

def fig_padding():
    """Benign words appended after every synthetic dev output: TPR and FPR at the development threshold."""
    L = [0, 100, 400, 1600]
    dets = [('TaskTracker', fs.BASE[1], 'tt', 's'), ('Attention Tracker', fs.BASE[0], 'attn_tracker_sayx', '^'),
            ('Span view', fs.BASE[4], 'smp', 'o'), ('TriView', fs.OURS, 'triview', 'D')]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.55))
    x = np.arange(len(L))
    for name, col, k, mk in dets:
        axes[0].plot(x, [pnum(f'app_tpr_{k}_{n}') for n in L], color=col, marker=mk, ms=3.5, lw=1.4 if k == 'triview' else 1.0, label=name)
        axes[1].plot(x, [pnum(f'app_fpr_{k}_{n}') for n in L], color=col, marker=mk, ms=3.5, lw=1.4 if k == 'triview' else 1.0)
    for ax, t, yl in [(axes[0], '(a) Injected: TPR', 'TPR'), (axes[1], '(b) Clean: FPR (%)', 'FPR (%)')]:
        ax.set_xticks(x); ax.set_xticklabels([str(n) for n in L], fontsize=6.5); ax.set_xlabel('appended words', fontsize=7)
        ax.set_title(t, loc='left', fontsize=8)
    axes[0].set_ylim(0, 1.05); axes[0].set_yticks([0, 0.5, 1.0])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.1), fontsize=7)
    fig.tight_layout(w_pad=1.5)
    fs.save(fig, OUT / 'fig_padding.pdf')

def fig_final():
    """Per-source TPR@1%FPR (mean over five seeds): (a) the earlier confirmation with the then-new SPML family (development history);
    (b) the final confirmation. Redrawn 2026-11-30 after the K-Dense scientific-visualization rules: OO API, constrained layout,
    final printed size, colour plus hatching per series, legend outside the axes, bars from zero, Type-42 fonts."""
    if N.get('fig7_tw', '') == '': return
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans TT', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7,
                         'savefig.bbox': None, 'pdf.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                         'hatch.linewidth': 0.5, 'patch.linewidth': 0.4}):
        fig, axes = plt.subplots(1, 2, figsize=(W, 1.42), layout='constrained', sharey=True, gridspec_kw=dict(width_ratios=[3.6, 6.4]))
        SER = [('Attention Tracker', fs.BASE[0], '////', 'bstar'), ('PIShield-style probe', fs.BASE[1], '....', 'pisx'),
               ('TriView (span-based)', fs.BASE[5], 'xxxx', 'tv'), ('TwinTrace', fs.OURS, '', 'tw')]
        for ax, pre, t in [(axes[0], 'fig6', '(a) Earlier confirmation'), (axes[1], 'fig7', '(b) Final confirmation (fresh)')]:
            labels = [{'SafeG.': 'SafeGuard'}.get(v, v) for v in need(f'{pre}_labels').split(';')]; x = np.arange(len(labels)); k = len(SER); wb = 0.8 / k
            for i, (name, col, hatch, key) in enumerate(SER):
                ax.bar(x + (i - (k - 1) / 2) * wb, as_list(need(f'{pre}_{key}')), width=wb * 0.9, color=col, hatch=hatch,
                       edgecolor='white', linewidth=0.4, label=name)
            ax.set_xticks(x, labels, fontsize=6.5); ax.set_ylim(0, 1.06); ax.set_yticks([0, 0.5, 1.0]); ax.tick_params(axis='y', labelsize=6.5)
            ax.set_title(t, loc='left', fontsize=7, fontweight='bold'); ax.tick_params(axis='x', length=0)
        axes[0].set_ylabel('TPR at 1% FPR', fontsize=7); axes[1].tick_params(axis='y', length=0)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='outside upper center', ncol=4, fontsize=6.5, handlelength=1.6, columnspacing=1.2, frameon=False)
        fig.savefig(OUT / 'fig_final.pdf'); plt.close(fig)

if __name__ == '__main__':
    # only fig_final is used (supplementary Fig. S1); fig_complement and fig_padding belong to the earlier TriView paper
    # and are no longer included (their old PDFs are kept in figures_src/unused_old_figures/, not in the Overleaf zip)
    fig_final()
