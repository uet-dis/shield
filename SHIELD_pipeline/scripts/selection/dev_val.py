import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
# Development report. ONLY inner-validation scores are read here.
import anal, numpy as np, sys, itertools
R = {n: anal.Run(n) for n in sys.argv[1].split(',')}
f = lambda r, p: r.score(p, 'val')['f1']
for n, r in R.items():
    print('=====', n, 'models', len(r.M))
    for p in ['FLAT'] + r.levels:
        k = r.pool(p, ('S', 'TE')); print('  %-12s' % p, ' '.join('%s/%s %.3f' % (q[2], q[1], r.M[q]['f1']) for q in k[:8]))
    b = r.pool('FLAT', ('S',))[0]; print('  flat S best', b[2], round(f(r, r.flat(b, 'val')), 2)); b = r.pool('FLAT', ('TE',))[0]; print('  flat TE best', b[2], round(f(r, r.flat(b, 'val')), 2))
    for v in (('S',), ('TE',), ('S', 'TE')):
        for rt in ('hard', 'soft'):
            o = ['single %.2f' % f(r, r.system(v, 1, 'SV', 'val', rt))]
            for K in (2, 3, 5, 7):
                o.append('K%d HV %.2f SV %.2f MI %.2f' % (K, f(r, r.system(v, K, 'HV', 'val', rt)), f(r, r.system(v, K, 'SV', 'val', rt)), f(r, r.system(v, K, 'MI', 'val', rt))))
            print('  ', '+'.join(v), rt, '|', ' | '.join(o))
