"""Result figures of the paper. usage: figs.py timing|cm|inject|all. Reads results/ only."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import json, sys, os, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
SHORT = dict(cic={'BENIGN': 'Benign', 'BASELINE REPLAY': 'Replay', 'BRUTE FORCE': 'Brute force', 'DELAY RESPONSE': 'Delay resp.', 'FRAME STACKING': 'Frame stack.', 'LENGTH MANIPULATION': 'Length man.', 'PAYLOAD INJECTION': 'Payload inj.', 'QUERY FLOODING': 'Query flood.', 'RECON': 'Recon'}, dnp3={'NORMAL': 'Normal', 'ARP_POISONING': 'ARP poisoning', 'DISABLE_UNSOLICITED': 'Disable unsol.', 'DNP3_ENUMERATE': 'Enumerate', 'DNP3_INFO': 'Info', 'INIT_DATA': 'Init data', 'MITM_DOS': 'MITM DoS', 'REPLAY': 'Replay', 'RESTART': 'Restart', 'STOP_APP': 'Stop app'}, iec={'NORMAL': 'Normal'})
def cm():
    from sklearn.metrics import confusion_matrix
    cmap = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e']); sysn = 'hierMI@S+TE+Q'
    fig, A = plt.subplots(1, 3, figsize=(7.1, 2.72), gridspec_kw=dict(width_ratios=[9, 10, 12]))
    for ax, d in zip(A, DS):
        z = np.load(paths.RESULTS + 'predictions/%s_main_f0_s42.npz' % d); c = [str(x) for x in z['classes']]; b = [i for i, x in enumerate(c) if x.upper() in ('BENIGN', 'NORMAL')]; o = b + [i for i in range(len(c)) if i not in b]
        M = confusion_matrix(z['y'], z[sysn], labels=o).astype(float); M = 100 * M / np.maximum(M.sum(1, keepdims=True), 1); n = len(o); ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect='equal')
        for i in range(n):
            for j in range(n):
                if M[i, j] >= 0.5: ax.text(j, i, '%.0f' % M[i, j], ha='center', va='center', fontsize=4.6, color='white' if M[i, j] > 55 else '#191919')
        nm = [SHORT[d].get(c[i], c[i]) for i in o]; ax.set_anchor('N')
        ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(nm, rotation=90, fontsize=5.2); ax.set_yticklabels(nm, fontsize=5.2); ax.tick_params(length=0, pad=1.5); ax.set_title(NAME[d], fontsize=8, weight='bold', loc='left', pad=4)
        ax.set_xticks(np.arange(-.5, n), minor=True); ax.set_yticks(np.arange(-.5, n), minor=True); ax.grid(which='minor', color='white', lw=0.8); ax.set_xlim(-.5, n - .5); ax.set_ylim(n - .5, -.5); ax.tick_params(which='minor', length=0)
        for s in ax.spines.values(): s.set_visible(False)
    A[0].set_ylabel('True class', labelpad=2); fig.text(0.5, 0.012, 'Predicted class', ha='center', va='bottom', fontsize=7); fig.subplots_adjust(0.085, 0.275, 0.995, 0.93, 0.42, 0); save(fig, 'cm')
def inject():
    E = json.load(open(paths.RESULTS + 'main/errprop.json')); ds = [d for d in ('cic', 'iec') if '%s|main|0|42' % d in E]; fig, A = plt.subplots(1, len(ds), figsize=(3.5, 1.75), sharey=False)
    for ax, d in zip(np.atleast_1d(A), ds):
        style(ax); ks = [k for k in E if k.startswith(d + '|main|')]; ep = [float(e) for e in E[ks[0]]['inject']]
        for rt, n, c, m in (('soft', 'Soft routing', '#257de0', 'o'), ('hard', 'Hard routing', '#f47230', 's')):
            v = np.array([[E[k]['inject'][e][rt][0] for e in E[k]['inject']] for k in ks]); mu, sd = v.mean(0), v.std(0, ddof=1) if len(ks) > 1 else 0 * v[0]
            ax.fill_between(np.array(ep) * 100, mu - sd, mu + sd, color=c, alpha=.12, lw=0); ax.plot(np.array(ep) * 100, mu, '-', color=c, lw=1.5, marker=m, ms=3.8, mec='white', mew=0.6, label=n)
        ax.set_title(NAME[d], fontsize=7.5, weight='bold', loc='left', pad=3); ax.set_xlabel('Level-2 decisions corrupted (%)', labelpad=1.5)
    np.atleast_1d(A)[0].set_ylabel('F1-macro (%)'); np.atleast_1d(A)[0].legend(frameon=False, fontsize=6.5, loc='lower left', handlelength=1.8, borderpad=0); fig.subplots_adjust(0.125, 0.205, 0.99, 0.89, 0.25, 0); save(fig, 'inject')
if __name__ == '__main__':
    for w in (['timing', 'cm'] if sys.argv[1] == 'all' else sys.argv[1].split(',')): globals()[w]()
