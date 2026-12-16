"""Result figures of the paper. usage: figs.py timing|all. Reads results/ only."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import json, sys, os, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Liberation Sans', 'pdf.fonttype': 42, 'font.size': 7, 'axes.linewidth': 0.6, 'axes.edgecolor': '#9c9c9c', 'xtick.color': '#444444', 'ytick.color': '#444444', 'axes.labelcolor': '#191919', 'text.color': '#191919', 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 0})
NAME = dict(cic='CIC-Modbus-2023', dnp3='DNP3', iec='IEC-104'); DS = ['cic', 'dnp3', 'iec']
SER = [('full-MI', 'SHIELD (MI)', '#257de0', 'o', '-'), ('context', 'Single context learner', '#f47230', 's', '-'), ('sequence', 'Sequence baseline', '#00b894', '^', '-'), ('static', 'Static pool', '#666666', 'D', '-')]
def save(fig, n): os.makedirs(paths.FIGURES, exist_ok=True); fig.savefig(paths.FIGURES + '%s.pdf' % n); fig.savefig(paths.FIGURES + '%s.png' % n, dpi=200); plt.close(fig); print('saved', n)
def style(ax):
    ax.grid(axis='y', color='#e4e4e4', lw=0.5); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
def timing():
    kinds = [('jitter_ms', 'Arrival jitter $\\sigma$', [0.1, 1, 10, 100, 1000, 5000], ['0.1 ms', '1', '10', '100', '1 s', '5']), ('packet_jitter_ms', 'Packet-level jitter $\\sigma$', [0.1, 1, 5, 10, 50, 100], ['0.1 ms', '1', '5', '10', '50', '100'])]
    fig, A = plt.subplots(2, 3, figsize=(7.1, 3.3), sharey='col')
    for j, d in enumerate(DS):
        R = json.load(open(paths.RESULTS + 'robustness/perturb_%s.json' % d)); lo, hi = 100, 0
        for i, (k, lab, lev, tl) in enumerate(kinds):
            ax = A[i, j]; style(ax); x = np.arange(len(lev) + 1)
            for s, n, c, m, ls in SER:
                v = np.array([R['clean|0'][s]['f1'][0]] + [R['%s|%g' % (k, l)][s]['f1'][0] for l in lev]); e = np.array([0] + [R['%s|%g' % (k, l)][s]['f1'][1] for l in lev])
                ax.fill_between(x, v - e, v + e, color=c, alpha=.12, lw=0); ax.plot(x, v, ls, color=c, lw=1.5, marker=m, ms=3.8, mec='white', mew=0.6, label=n, zorder=3 + (s == 'full-MI')); lo, hi = min(lo, v.min()), max(hi, v.max())
            ax.set_xticks(x); ax.set_xticklabels(['none'] + tl); ax.set_xlabel(lab, labelpad=1.5)
            if i == 0: ax.set_title(NAME[d], fontsize=8, weight='bold', loc='left', pad=4)
            if j == 0: ax.set_ylabel('F1-macro (%)')
        for i in (0, 1): A[i, j].set_ylim(10 * np.floor((lo - 1) / 10), min(100, 10 * np.ceil((hi + 1) / 10)))
    h, l = A[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=7.2, handlelength=2.0, columnspacing=2.2, bbox_to_anchor=(0.5, 1.005)); fig.subplots_adjust(0.062, 0.095, 0.995, 0.865, 0.17, 0.48); save(fig, 'timing')
if __name__ == '__main__':
    for w in (['timing'] if sys.argv[1] == 'all' else sys.argv[1].split(',')): globals()[w]()
