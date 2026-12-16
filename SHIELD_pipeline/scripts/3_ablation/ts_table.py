"""Effect of the raw timestamp as an input feature (the original notebooks used it in the random-split rows). -> results/timestamp.json"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, glob, os, json, numpy as np
out = {}
for n in ('cic', 'dnp3', 'iec'):
    out[n] = {}
    for p in ('main', 'random'):
        dr = anal.CACHE + '%s/%s_ts/f0_s42/' % (n, p)
        if not os.path.exists(dr + 'meta.npz'): print('missing', dr); continue
        m = np.load(dr + 'meta.npz'); y = anal.ds(n).y[m['te']]; b = anal.ds(n).benign; out[n][p] = {}
        for f in sorted(glob.glob(dr + 'FLAT__S__*.npz')):
            z = np.load(f); k = os.path.basename(f)[:-4].split('__')[2]; out[n][p][k] = {a: round(v, 3) for a, v in anal.metrics(y, z['classes'][z['test'].argmax(1)].astype(object), b).items()}
        print(n, p, {k: (v['acc'], v['f1']) for k, v in out[n][p].items()})
json.dump(out, open(paths.RESULTS + 'ablation/timestamp.json', 'w'), indent=1)
