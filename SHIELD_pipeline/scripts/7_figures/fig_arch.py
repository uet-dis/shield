"""Simplified architecture figure (figures/SHIELD.pdf)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'Liberation Sans', 'pdf.fonttype': 42, 'font.size': 8})
INK, MUT, LINE = '#1b1f24', '#57606a', '#8c959f'; C = dict(a='#eef2f6', b='#e3edf9', c='#e6f2ec', d='#fbeee0'); E = dict(a='#8c959f', b='#3b73b9', c='#2f7d5b', d='#b5651d')
fig, ax = plt.subplots(figsize=(7.4, 2.55)); ax.set_xlim(0, 148); ax.set_ylim(0, 51); ax.axis('off')
def box(x, y, w, h, t, k, fs=7.4, bold=False, col=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.1', fc=C[k], ec=E[k], lw=0.9)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=col, weight='bold' if bold else 'normal', linespacing=1.25)
def arr(p, q, c=LINE, r=0.0, ls='-'): ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=0.95, color=c, connectionstyle='arc3,rad=%g' % r, linestyle=ls, shrinkA=0, shrinkB=0))
def head(x, n, t, k): ax.text(x, 48.6, n, ha='left', va='center', fontsize=8.4, weight='bold', color=E[k]); ax.text(x + 4.2, 48.6, t, ha='left', va='center', fontsize=8.0, weight='bold', color=INK)
head(1, '1', 'Flow stream', 'a'); head(28, '2', 'Causal views of a flow', 'b'); head(70, '3', 'Experts per level, fused by MI', 'c'); head(124, '4', 'Alert', 'd')
box(1, 17, 20, 15, 'time-ordered\nflow records\n(passive tap)', 'a')
box(28, 32, 34, 10, 'S   static flow features', 'b'); box(28, 19.5, 34, 10, 'TE   S + timing descriptors\n+ GRU embedding', 'b'); box(28, 7, 34, 10, 'Q   window of the last W flows', 'b')
for y in (37, 24.5, 12): arr((21, 24.5), (28, y))
box(70, 31, 14.5, 13, 'Level 1\nbenign /\nattack', 'c'); box(88.5, 31, 14.5, 13, 'Level 2\nplatform /\ncontext', 'c'); box(107, 31, 13, 13, 'Level 3\nattack\ntype', 'c')
arr((84.5, 37.5), (88.5, 37.5), E['c']); arr((103, 37.5), (107, 37.5), E['c']); ax.text(105, 46.0, 'soft routing', ha='center', va='center', fontsize=6.4, color=E['c'])
box(70, 7, 50, 15.5, 'Mutual Inference, for each flow and level\ntop-K experts weighted by per-class\nreliability and agreement', 'c', 7.2)
for x in (77.2, 95.7, 113.5): arr((x, 22.5), (x, 31), E['c'])
for y in (37, 24.5, 12): arr((62, y), (70, 14.8 if y < 37 else 18.5), r=0.0)
box(126, 17, 21, 15, 'benign, or\nplatform + type\n+ confidence', 'd'); arr((120, 37.5), (126, 27), E['c'])
ax.plot([1, 120], [2.6, 2.6], color=LINE, lw=0.8, ls=(0, (3, 2))); ax.text(60, 2.6, 'fitted on the chronologically earlier partition only; experts, K and MI parameters chosen on inner validation', ha='center', va='center', fontsize=6.6, color=MUT, bbox=dict(fc='white', ec='none', pad=1.5))
fig.subplots_adjust(0.005, 0.01, 0.995, 0.995); fig.savefig(paths.FIGURES + 'SHIELD.pdf'); fig.savefig(paths.FIGURES + 'SHIELD.png', dpi=170)
