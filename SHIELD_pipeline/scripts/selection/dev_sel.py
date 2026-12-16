import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
# Choice of the global settings. ONLY inner-validation scores of MAIN / seed 42 are read here.
import anal, systems as Y, numpy as np, sys, itertools, json
N = sys.argv[1].split(','); W = int(sys.argv[2]) if len(sys.argv) > 2 else 50; Y.F['W'] = W; R = {n: anal.Run(n) for n in N}
f = lambda r, p: r.score(p, 'val')['f1']
print('W =', W); hdr = '%-8s %-3s %-5s' % ('pool', 'K', 'route')
for v in ('S', 'TE', 'S+TE', 'Q', 'S+Q', 'TE+Q', 'S+TE+Q'):
    for K in (1, 3, 5, 7):
        for rt in ('soft', 'hard'):
            row = {}
            for m in (('SV',) if K == 1 else ('HV', 'SV', 'MI')): row[m] = [f(R[n], Y.hier(R[n], v, K, m, 'val', rt)) for n in N]
            print('%-8s K%d %-5s' % (v, K, rt), ' | '.join('%s %s mean %.2f' % (m, ' '.join('%.2f' % x for x in q), np.mean(q)) for m, q in row.items()), flush=True)
    print('%-8s flat  ' % v, ' | '.join('K%d %s %s mean %.2f' % (K, m, ' '.join('%.2f' % x for x in q), np.mean(q)) for K, m in ((1, 'SV'), (5, 'SV'), (5, 'MI')) for q in [[f(R[n], Y.flat(R[n], v, K, m, 'val')) for n in N]]), flush=True)
