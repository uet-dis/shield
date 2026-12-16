"""Significance of the differences between systems. Reads stored predictions only.
Paired units: the 5 seeds of MAIN (same test rows) and the folds of EW5 / EW5-XDAY (different test rows)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import numpy as np, json, glob, os, stats, anal
P = {}
for f in sorted(glob.glob(paths.RESULTS + 'predictions/*.npz')):
    n, proto, fo, se = os.path.basename(f)[:-4].split('_'); z = np.load(f); P[(n, proto, int(fo[1:]), int(se[1:]))] = {k: z[k] for k in z.files}
S = json.load(open(paths.RESULTS + 'main/scores.json')); U = 'S+TE+Q'
PAIRS = [('MI vs SV', 'hierMI/' + U, 'hierSV/' + U), ('MI vs HV', 'hierMI/' + U, 'hierHV/' + U), ('MI vs best single expert', 'hierMI/' + U, 'hier1/BEST'), ('hierarchy vs flat (MI)', 'hierMI/' + U, 'flatMI/' + U),
         ('hierarchy vs flat (S, single)', 'hier1/S', 'flat1/S'), ('hierarchy vs flat (TE, single)', 'hier1/TE', 'flat1/TE'), ('context TE vs static', 'hier1/TE', 'hier1/S'), ('sequence experts added', 'hierMI/' + U, 'hierMI/S+TE'), ('MI vs SV (S+TE pool)', 'hierMI/S+TE', 'hierSV/S+TE'),
         ('SHIELD vs LSTM', 'hierMI/' + U, 'seq/LSTM'), ('SHIELD vs CNN-LSTM', 'hierMI/' + U, 'seq/CNNLSTM'), ('SHIELD vs flow Transformer', 'hierMI/' + U, 'seq/FlowTrans'), ('SHIELD vs CNN-Transformer', 'hierMI/' + U, 'seq/CNNTrans'), ('SHIELD vs FT-Transformer', 'hierMI/' + U, 'flat/S/FTT'), ('SHIELD vs best static', 'hierMI/' + U, 'flat1/S'), ('static pool vs best static', 'hierMI/S', 'flat1/S'), ('SHIELD vs static pool', 'hierMI/' + U, 'hierMI/S'), ('reliability per class vs global', 'hierMI/' + U, 'hierMI_global/' + U), ('MI revised vs MI submitted', 'hierMI/' + U, 'hierMIold/' + U)]
out = {}
for t, a, b in PAIRS:
    o = {'main': {}, 'folds': {}}
    for n in ('cic', 'dnp3', 'iec'):
        R = []
        for k in sorted(P):
            if k[0] != n or k[1] != 'main': continue
            z = P[k]; y, pa, pb = z['y'], z[a.replace('/', '@')], z[b.replace('/', '@')]; m = stats.mcnemar(y, pa, pb); d = stats.boot(y, pa, pb, 10000, k[3]); R.append(dict(seed=k[3], n10=m[0], n01=m[1], p_mcnemar=m[2], dF1=d[0], lo=d[1], hi=d[2], p_boot=d[3], dAcc=100 * ((pa == y).mean() - (pb == y).mean())))
        if R: o['main'][n] = R
    d = []
    for k, v in S.items():
        n, proto, fo, se = k.split('|')
        if proto in ('ew', 'ewx') and a in v and b in v: d.append((k, v[a]['f1'] - v[b]['f1'], v[a]['bfar'] - v[b]['bfar']))
    if d:
        x = [q[1] for q in d]; o['folds'] = dict(n=len(x), mean=float(np.mean(x)), sd=float(np.std(x, ddof=1)), median=float(np.median(x)), wins=int((np.array(x) > 0).sum()), losses=int((np.array(x) < 0).sum()), p_wilcoxon=stats.wilcoxon(x), p_tost_1pp=stats.tost(x, 1.0), per_fold={q[0]: round(q[1], 3) for q in d})
    out[t] = o
pv = [(t, o['folds']['p_wilcoxon']) for t, o in out.items() if o['folds']]; h = stats.holm([p for _, p in pv]) if pv else []
for (t, _), q in zip(pv, h): out[t]['folds']['p_holm'] = float(q)
json.dump(out, open(paths.RESULTS + 'main/significance.json', 'w'), indent=1)
for t, o in out.items():
    print(t); [print('   MAIN %-5s dF1 %s | McNemar p %s' % (n, ' '.join('%+.2f' % r['dF1'] for r in R), ' '.join('%.3g' % r['p_mcnemar'] for r in R))) for n, R in o['main'].items()]
    if o['folds']: print('   FOLDS', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o['folds'].items() if k != 'per_fold'})
