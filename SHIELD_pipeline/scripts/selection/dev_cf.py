import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
# Global settings with cross-fitting: experts are ranked and reliabilities estimated on one half of the inner validation part,
# the fused system is scored on the other half. No test row is read.
import anal, systems as Y, numpy as np, sys, itertools, json
from sklearn.metrics import f1_score
N = sys.argv[1].split(','); R = {n: anal.Run(n) for n in N}
class CF:
    def __init__(s, r):
        s.r = r; h = r.half(); s.parts = [(h, ~h), (~h, h)]; s.rank = {}
        for i, (fit, ev) in enumerate(s.parts):
            for k in r.M:
                p = anal.probs_of(r.name)[k[0]]; g = p['rows'][r.vi] & fit; t = p['target'][r.vi][g]; q = r.M[k]['cls'][r.M[k]['val'][g].argmax(1)]
                s.rank[(i, k)] = f1_score(t.astype(str), q.astype(str), average='macro', labels=list(r.M[k]['cls']), zero_division=0)
    def keys(s, i, p, vs, K): return sorted([k for k in s.r.M if k[0] == p and k[1] in vs], key=lambda k: (-round(s.rank[(i, k)], 6), k[2], k[1]))[:K]
    def level(s, i, p, ks, ev, m, rel, kw):
        P = s.r.P(ks, 'val')[:, ev]
        if len(ks) == 1: return P[0]
        return anal.FUSE[m](P, rel=s.r.rel(ks, rel, s.parts[i][0]) if m == 'MI' else None, **kw)
    def run(s, v, K, m, rt='soft', rel='cls', flat=False, **kw):
        r = s.r; vs = Y.views(v); out = np.empty(len(r.vi), object)
        for i, (fit, ev) in enumerate(s.parts):
            if flat:
                ks = s.keys(i, 'FLAT', vs, K); out[ev] = r.M[ks[0]]['cls'][s.level(i, 'FLAT', ks, ev, m, rel, kw).argmax(1)]
            else:
                Q = {p: s.level(i, p, s.keys(i, p, vs, K), ev, m, rel, kw) for p in r.levels}; y = r.y['val']; r.y['tmp'] = y[ev]; out[ev] = r.decode(Q, 'tmp', rt); del r.y['tmp']
        return r.score(out, 'val')['f1']
C = {n: CF(R[n]) for n in N}; show = lambda t, q: print('%-34s' % t, ' '.join('%.2f' % x for x in q), ' mean %.2f' % np.mean(q), flush=True); res = {}
for v in ('S', 'TE', 'S+TE', 'Q', 'S+TE+Q'):
    for flat in (False, True):
        for K in (1, 2, 3, 5, 7, 9):
            for m in (('SV',) if K == 1 else ('HV', 'SV', 'MI')):
                if v == 'Q' and K > 4: continue
                q = [C[n].run(v, K, m, flat=flat) for n in N]; res['%s|%s|K%d|%s' % ('flat' if flat else 'hier', v, K, m)] = q; show('%s %-7s K%d %s' % ('flat' if flat else 'hier', v, K, m), q)
print('--- routing'); [show('%s K%d MI %s' % (v, K, rt), [C[n].run(v, K, 'MI', rt) for n in N]) for v in ('S', 'S+TE', 'S+TE+Q') for K in (1, 5) for rt in ('soft', 'hard')]
print('--- MI grid on S+TE+Q')
for K in (3, 5, 7):
    Z = []
    for w, T, lam, rel in itertools.product([(.4, .4, .2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.2, .2, .6), (.5, .5, 0), (.2, .6, .2), (.6, .2, .2), (0, .5, .5)], (.02, .05, .1, .2, .5), (0, .85), ('cls', 'f1')):
        q = [C[n].run('S+TE+Q', K, 'MI', rel=rel, a=w[0], b=w[1], g=w[2], T=T, lam=lam) for n in N]; Z.append((np.mean(q), q, w, T, lam, rel))
    Z.sort(key=lambda z: -z[0]); d = [z for z in Z if z[2:] == ((.4, .4, .2), .1, .85, 'cls')][0]
    show('K%d defaults of the paper' % K, d[1]); [show('K%d %s' % (K, str(z[2:])), z[1]) for z in Z[:4]]; print('   grid min/median/max %.2f %.2f %.2f' % (Z[-1][0], np.median([z[0] for z in Z]), Z[0][0]))
json.dump(res, open(paths.RESULTS + 'selection/dev_cf_%s.json' % '_'.join(N), 'w'), indent=1)
