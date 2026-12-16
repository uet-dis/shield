"""Segmentation ablation on the test partition (MAIN, seed 42): mean F1-macro of four tree learners (flat) per view. -> results/seg_test.json"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, numpy as np, os, json
T = [('adaptive', ''), ('time-out', '_hard'), ('fixed length', '_fixed'), ('none', '_none')]; L = ['RF', 'XGB', 'CatBoost', 'LightGBM']; out = {}
for d in ('cic', 'dnp3', 'iec'):
    D = anal.ds(d); out[d] = {}
    for nm, t in T:
        o = {}
        for v in ('T', 'E', 'TE'):
            s = []
            for l in L:
                dr = anal.CACHE + '%s/main%s/f0_s42/' % (d, t); f = dr + 'FLAT__%s__%s.npz' % (v, l)
                if not os.path.exists(f): continue
                z = np.load(f); te = np.load(dr + 'meta.npz')['te']; s.append(anal.metrics(D.y[te], z['classes'][z['test'].argmax(1)].astype(object), D.benign)['f1'])
            if len(s) == len(L): o[v] = float(np.mean(s))
        out[d][nm] = o
    z = [anal.metrics(D.y[np.load(anal.CACHE + '%s/main/f0_s42/meta.npz' % d)['te']], q['classes'][q['test'].argmax(1)].astype(object), D.benign)['f1'] for q in (np.load(anal.CACHE + '%s/main/f0_s42/FLAT__S__%s.npz' % (d, l)) for l in L)]; out[d]['static'] = {'S': float(np.mean(z))}
    print(d, {k: {a: round(b, 2) for a, b in v.items()} for k, v in out[d].items()})
df = [abs(out[d][k]['TE'] - out[d]['adaptive']['TE']) for d in ('cic', 'dnp3', 'iec') for k in ('time-out', 'fixed length', 'none') if 'TE' in out[d][k] and 'TE' in out[d]['adaptive']]; out['max_abs_diff'] = max(df) if df else None; out['n_compared'] = len(df); print(out['max_abs_diff'], len(df), 'of 9')
json.dump(out, open(paths.RESULTS + 'ablation/seg_test.json', 'w'), indent=1)
