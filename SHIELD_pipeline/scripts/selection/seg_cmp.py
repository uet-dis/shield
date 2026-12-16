import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
# validation-only comparison of segmentation rules (four tree learners, seed 42, MAIN training partition)
import glob, os, numpy as np, sys
T = [('adaptive', ''), ('tol 1 ms', '_tol1ms'), ('tol 10 ms', '_tol10ms'), ('hard', '_hard'), ('fixed 20', '_fixed'), ('none', '_none'), ('tau 90 s', '_tau90')]; L = ['RF', 'XGB', 'CatBoost', 'LightGBM']
for ds, probs in (('cic', ['FLAT', 'L2', 'L3_SCADA', 'L3_IED']), ('dnp3', ['FLAT', 'L1', 'L3_ALL']), ('iec', ['FLAT', 'L1', 'L2', 'L3_COMMAND', 'L3_FLOOD'])):
    print('==', ds)
    for nm, tag in T:
        o = []
        for p in probs:
            for v in ('T', 'E', 'TE'):
                a = [float(np.load(f)['val_f1']) for l in L for f in [paths.CACHE + '%s/main%s/f0_s42/%s__%s__%s.npz' % (ds, tag, p, v, l)] if os.path.exists(f)]; o.append('%s/%s %.3f%s' % (p[-6:], v, np.mean(a), '' if len(a) == 4 else '(%d)' % len(a)) if a else '%s/%s  --  ' % (p[-6:], v))
        if any('0.' in q for q in o): print('%-10s' % nm, ' '.join(o))
    print('static    ', ' '.join('%s/S %.3f' % (p[-6:], np.mean([float(np.load(paths.CACHE + '%s/main/f0_s42/%s__S__%s.npz' % (ds, p, l))['val_f1']) for l in L])) for p in probs))
