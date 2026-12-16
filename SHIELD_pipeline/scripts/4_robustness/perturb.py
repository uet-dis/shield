"""Sensitivity of the temporal context to network timing. Frozen system of MAIN / seed 42, perturbed test stream.
usage: perturb.py <ds> [tag]"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, infer, noise, data, numpy as np, json, os, sys, time
assert os.path.exists(paths.FROZEN)
n = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else ''; D = infer.Deployed(n, tag=tag); r = D.run; K = Y.F['K']; REP = 5
X, ts, y, b = D.d.X[r.te], D.d.ts[r.te], D.d.y[r.te], D.d.benign; mi = Y.F['mi']; RT = Y.F['routing']
SYS = {'static': (Y.keys(r, 'S', K), 'MI'), 'context': (Y.keys(r, 'TE', 1), 'SV'), 'full-SV': (Y.keys(r, Y.F['pool'], K), 'SV'), 'full-HV': (Y.keys(r, Y.F['pool'], K), 'HV'), 'full-MI': (Y.keys(r, Y.F['pool'], K), 'MI')}
best = max((Y.seq_best(r, s) for s in Y.SEQ), key=lambda k: r.M[k]['f1']); cls = {k: r.M[k]['cls'] for k in r.M}
def evaluate(X2, t2, ix, gaps=None):
    need = set(k[1] for ks, _ in SYS.values() for q in ks.values() for k in q) | {best[1]}; V = D.views(X2, t2, need, gaps)
    P = {k: D.proba(k, V) for k in set(k for ks, _ in SYS.values() for q in ks.values() for k in q)}; m = ix >= 0; o = {}
    for s, (ks, me) in SYS.items(): p, _ = D.predict(ks, None, None, me, RT, Y.F['rel'], P=P, **(mi if me == 'MI' else {})); o[s] = anal.metrics(y[ix[m]], p[m], b)
    p = cls[best][D.proba(best, V).argmax(1)].astype(object); o['sequence'] = anal.metrics(y[ix[m]], p[m], b); return o
ms = 1e3; J = [0.1, 1, 5, 10, 50, 100, 500, 1000, 5000]; plan = [('clean', 0, lambda g: (X, ts, np.arange(len(ts))))]
for s in J: plan.append(('jitter_ms', s, lambda g, s=s: noise.jitter(X, ts, g, s * ms)))
for s in (10, 100, 1000, 5000, 30000): plan.append(('spike_ms', s, lambda g, s=s: noise.spikes(X, ts, g, s * ms)))
for s in (100, 1000, 5000, 30000): plan.append(('congestion_ms', s, lambda g, s=s: noise.congestion(X, ts, g, s * ms)))
for s in (1, 10, 100, 1000, 10000, 60000): plan.append(('round_ms', s, lambda g, s=s: noise.rounding(X, ts, g, s * ms, shuffle=True)))
for p in (.01, .05, .1, .2, .3, .5): plan.append(('loss', p, lambda g, p=p: noise.loss(X, ts, g, p)))
B = D.d.X[r.tr][D.d.y[r.tr] == b]
for q in (.25, .5, 1, 2, 5): plan.append(('interleave', q, lambda g, q=q: noise.interleave(X, ts, g, B, q)))
def pj(g, s): X2 = noise.packet_jitter(X, D.d.feats, g, s * ms); return noise.jitter(X2, ts, g, s * ms)
for s in (0.1, 1, 5, 10, 50, 100): plan.append(('packet_jitter_ms', s, lambda g, s=s: pj(g, s)))
out = {}; f = paths.RESULTS + 'robustness/perturb_%s%s.json' % (n, tag)
for kind, lev, fn in plan:
    t0 = time.time(); R = [evaluate(*fn(np.random.RandomState(100 + i))) for i in range(1 if kind == 'clean' else REP)]
    out['%s|%g' % (kind, lev)] = {s: {q: [float(np.mean([z[s][q] for z in R])), float(np.std([z[s][q] for z in R]))] for q in ('acc', 'f1', 'dr', 'far', 'bfar', 'adr')} for s in R[0]}
    json.dump(out, open(f, 'w'), indent=1); print(n, '%-17s %8g' % (kind, lev), ' '.join('%s %.2f' % (s, v['f1'][0]) for s, v in out['%s|%g' % (kind, lev)].items()), '%.0fs' % (time.time() - t0), flush=True)
