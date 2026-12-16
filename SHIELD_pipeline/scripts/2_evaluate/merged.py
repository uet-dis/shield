"""Secondary analysis: DNP3 scored after merging two pairs of commands that serve the same purpose and leave almost identical flows
(the Nmap scans ENUMERATE / INFO and the application-control requests INIT_DATA / STOP_APP), as COLD / WARM_RESTART are merged in the paper.
Only the scoring changes: predictions and models stay as they are. -> results/merged.json"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import numpy as np, glob, json, os, anal
MAP = {'DNP3_ENUMERATE': 'SCAN', 'DNP3_INFO': 'SCAN', 'INIT_DATA': 'APP_CONTROL', 'STOP_APP': 'APP_CONTROL'}
SY = ['flat/S/CatBoost', 'flat/S/XGB', 'seq/FlowTrans', 'seq/CNNTrans', 'hierMI/S', 'hierMI/S+TE', 'hierSV/S+TE+Q', 'hierMI/S+TE+Q']; out = {}
for f in sorted(glob.glob(paths.RESULTS + 'predictions/dnp3_*.npz')):
    n, proto, fo, se = os.path.basename(f)[:-4].split('_'); z = np.load(f); c = np.array([MAP.get(str(x), str(x)) for x in z['classes']], object); y = c[z['y']]; o = {}
    for s in SY:
        k = s.replace('/', '@')
        if k in z.files: o[s] = {a: round(b, 3) for a, b in anal.metrics(y, c[z[k]], 'NORMAL').items()}
    out['dnp3|%s|%s|%s' % (proto, fo[1:], se[1:])] = o
json.dump(out, open(paths.RESULTS + 'main/merged.json', 'w'), indent=1)
for p in ('main', 'ew', 'random'):
    r = [v for k, v in out.items() if k.split('|')[1] == p]
    if r: print(p, len(r)); [print('   %-18s acc %.2f  f1 %.2f  (f1 original classes in scores.json)' % (s, np.mean([x[s]['acc'] for x in r]), np.mean([x[s]['f1'] for x in r]))) for s in SY]
