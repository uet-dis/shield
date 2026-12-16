"""Scores of SHIELD and of the static tree models on the published parts of DNP3 (11 classes) and IEC-104 (12 classes), from the stored predictions (seed 42). Writes JSON to stdout."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, anal, systems as Y
out = {}
for key, ds in (('dnp3', 'dnp3pub'), ('iec', 'iec')):
    r = anal.Run(ds, 'published', 0, 42); y = r.y['test']; U = 'S+TE+Q'
    o = {'SHIELD': Y.hier(r, U, 5, 'MI'), 'static pool': Y.hier(r, 'S', 5, 'MI')}
    o.update({l: r.flat(('FLAT', 'S', l)) for l in ('RF', 'ET', 'XGB', 'CatBoost', 'LightGBM')})
    out[key] = {'n_test': int(len(y)), 'classes': int(len(set(y)))}
    for k, v in o.items():
        x = r.score(v); b = v != 'NORMAL'; t = y != 'NORMAL'; tp = int((b & t).sum()); fp = int((b & ~t).sum()); fn = int((~b & t).sum()); tn = int((~b & ~t).sum())
        out[key][k] = {'f1': float(x['f1']), 'acc': float(x['acc']), 'dr': float(x['dr']), 'far': float(x['far']),
                       'bin_acc': 100 * (tp + tn) / len(y), 'bin_prec': 100 * tp / (tp + fp), 'bin_rec': 100 * tp / (tp + fn), 'bin_f1': 200 * tp / (2 * tp + fp + fn), 'bin_far': 100 * fp / (fp + tn)}
print(json.dumps(out, indent=1))
