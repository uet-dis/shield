"""CIC-Modbus-2023 with the clock of DNP3 / IEC-104 (timestamps cut to 1 s, order inside a second shuffled): complete system retrained, main split, seed 42.
Compares with the system trained on the original microsecond timestamps. The test rows are the same, only their order inside a second differs. -> results/cic1s.json"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, json, numpy as np, os
out = {}; U = 'S+TE+Q'
for n in ('cic', 'cic1s'):
    r = anal.Run(n, 'main', 0, 42); d = r.d; o = {}
    miss = [(p, v, l) for p in r.levels for v in ('S', 'TE') for l in Y.EXPERTS if l not in Y.SEQ and (p, v, l) not in r.M] + [(p, 'W50', l) for p in r.levels for l in Y.SEQ if (p, 'W50', l) not in r.M]
    if miss: print(n, 'missing experts:', miss[:8], len(miss))
    for k, f in (('hier1/S', lambda: Y.hier(r, 'S', 1, 'SV')), ('hier1/TE', lambda: Y.hier(r, 'TE', 1, 'SV')), ('hierMI/S', lambda: Y.hier(r, 'S', 5, 'MI')), ('hierMI/S+TE', lambda: Y.hier(r, 'S+TE', 5, 'MI')), ('hierSV/' + U, lambda: Y.hier(r, U, 5, 'SV')), ('hierMI/' + U, lambda: Y.hier(r, U, 5, 'MI'))):
        o[k] = {a: round(b, 3) for a, b in r.score(f()).items()}
    for t in ('CatBoost', 'XGB', 'RF', 'ET', 'LightGBM'):
        for v in ('S', 'TE'): o['flat/%s/%s' % (v, t)] = {a: round(b, 3) for a, b in r.score(r.flat(('FLAT', v, t))).items()}
    g = np.diff(d.ts); o['_info'] = dict(zero_gap_share=float((g == 0).mean()), n_test=int(len(r.te)), missing=len(miss)); out[n] = o
json.dump(out, open(paths.RESULTS + 'ablation/cic1s.json', 'w'), indent=1)
for k in out['cic']:
    if k[0] != '_': print('%-18s us clock: f1 %.2f acc %.2f | 1 s clock: f1 %.2f acc %.2f | diff %+.2f' % (k, out['cic'][k]['f1'], out['cic'][k]['acc'], out['cic1s'][k]['f1'], out['cic1s'][k]['acc'], out['cic1s'][k]['f1'] - out['cic'][k]['f1']))
print({n: out[n]['_info'] for n in out})
