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
C = {n: CF(R[n]) for n in N}; show = lambda t, q: print('%-40s' % t, ' '.join('%.2f' % x for x in q), ' mean %.2f' % np.mean(q), flush=True)
W = {'paper (.4,.4,.2) T.1': dict(a=.4, b=.4, g=.2, T=.1), 'ctx only T.05': dict(a=0, b=0, g=1, T=.05), 'ctx only T.02': dict(a=0, b=0, g=1, T=.02), 'ctx only T.01': dict(a=0, b=0, g=1, T=.01), '(.1,.1,.8) T.02': dict(a=.1, b=.1, g=.8, T=.02), '(.2,.2,.6) T.02': dict(a=.2, b=.2, g=.6, T=.02), '(.2,.2,.6) T.05': dict(a=.2, b=.2, g=.6, T=.05),
     '(0,.2,.8) T.02': dict(a=0, b=.2, g=.8, T=.02), '(.2,0,.8) T.02': dict(a=.2, b=0, g=.8, T=.02), 'conf only T.1': dict(a=1, b=0, g=0, T=.1), 'agr only T.1': dict(a=0, b=1, g=0, T=.1), 'conf only T.02': dict(a=1, b=0, g=0, T=.02), 'agr only T.02': dict(a=0, b=1, g=0, T=.02)}
for flat in (False, True):
    for v in ('S+TE', 'S+TE+Q'):
        for K in (3, 5, 7, 9):
            t = '%s %s K%d ' % ('flat' if flat else 'hier', v, K)
            for m in ('HV', 'SV'): show(t + m, [C[n].run(v, K, m, flat=flat) for n in N])
            for w, kw in W.items(): show(t + 'MI ' + w, [C[n].run(v, K, 'MI', flat=flat, **kw) for n in N])
