"""Rules A and B (source of expert ranking and reliability; refit policy of the neural experts), decided on EW folds whose test blocks lie inside the training partition of MAIN.
A: where do ranking and reliability of the experts come from? inner = last 20 % of the training period, fc = forward-chained folds, both = pooled.
B: refit policy of neural experts."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, numpy as np, json, sys, itertools
from amend import complete
DS = sys.argv[1].split(','); FO = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [2, 3]; R = {}
for n in DS:
    for f in FO:
        if not complete(anal.CACHE + '%s/ew/f%d_s42/' % (n, f), n): print('incomplete', n, f); continue
        for pol in ('refit', 'none', 'mean'):
            r = anal.Run(n, 'ew', f, 42, refit=pol)
            for pool in ('S', 'S+TE', 'S+TE+Q'):
                for rank in ('inner', 'fc', 'both'):
                    R[(n, f, pol, pool, rank, 'SV')] = r.score(Y.hier(r, pool, 5, 'SV', rank=rank))['f1']; R[(n, f, pol, pool, rank, 'HV')] = r.score(Y.hier(r, pool, 5, 'HV', rank=rank))['f1']
                    for rel in ('cls', 'fc', 'both'): R[(n, f, pol, pool, rank, 'MI-' + rel)] = r.score(Y.hier(r, pool, 5, 'MI', rank=rank, rel=rel))['f1']
                R[(n, f, pol, pool, '-', 'single')] = r.score(Y.hier(r, pool, 1, 'SV'))['f1']; R[(n, f, pol, pool, 'fc', 'single')] = r.score(Y.hier(r, pool, 1, 'SV', rank='fc'))['f1']
json.dump({'|'.join(map(str, k)): v for k, v in R.items()}, open(paths.RESULTS + 'selection/amend2.json', 'w'), indent=1)
for pol in ('refit', 'none', 'mean'):
    for pool in ('S', 'S+TE', 'S+TE+Q'):
        for rank, m in [('-', 'single'), ('fc', 'single')] + list(itertools.product(('inner', 'fc', 'both'), ('HV', 'SV', 'MI-cls', 'MI-fc', 'MI-both'))):
            v = {n: [R[(n, f, pol, pool, rank, m)] for f in FO if (n, f, pol, pool, rank, m) in R] for n in DS}; v = {n: x for n, x in v.items() if x}
            if v: print('%-5s %-7s rank=%-5s %-8s' % (pol, pool, rank, m), ' | '.join('%s %s' % (n, ' '.join('%.2f' % a for a in x)) for n, x in v.items()), '| mean %.2f' % np.mean([np.mean(x) for x in v.values()]))
