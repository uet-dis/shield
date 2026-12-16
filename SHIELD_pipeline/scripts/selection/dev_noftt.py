"""Inner validation only: does the fused system need FT-Transformer experts? (cross-fitted MI, MAIN seed 42 and 43 where available)"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, numpy as np, os
ALL = anal.LEARNERS + Y.SEQ; NO = [l for l in ALL if l != 'FTT']
for n in ('dnp3', 'iec', 'cic'):
    for s in (42, 43):
        r = anal.Run(n, 'main', 0, s)
        if not all(any(k[0] == p and k[1] == 'TE' and k[2] == 'XGB' for k in r.M) and sum(k[0] == p and k[1] == 'W50' for k in r.M) >= 3 for p in r.levels): print('skip', n, s); continue
        for pool in ('S', 'S+TE', 'S+TE+Q'):
            print(n, s, '%-7s' % pool, ' '.join('%s with %.2f without %.2f |' % (m, r.score(Y.hier(r, pool, 5, m, 'val', learners=ALL), 'val')['f1'], r.score(Y.hier(r, pool, 5, m, 'val', learners=NO), 'val')['f1']) for m in ('SV', 'MI')),
                  'FTT in top-5 of:', [p for p in r.levels if any(k[2] == 'FTT' for k in r.pool(p, Y.views(pool))[:5])], 'FTT files', sum(k[2] == 'FTT' and k[0] != 'FLAT' for k in r.M))
