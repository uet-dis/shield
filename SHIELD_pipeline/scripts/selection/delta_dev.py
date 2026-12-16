"""Choice of the timing tolerance delta (CIC only; the other datasets are bounded by their 1 s resolution).
Trained on clean inner-training rows, scored on inner-validation rows while the arrival times of the whole stream are jittered.
The test partition is never read."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import data, context, models, noise, numpy as np, json, sys
from sklearn.metrics import f1_score
d = data.load('cic'); tr, te = data.split_main(d); va = data.inner_val(d, tr); fit = ~va; X = np.nan_to_num(d.X[tr]); X = X[:, X.std(0) > 0]; ts = d.ts[tr]
cls = sorted(set(d.y)); y = np.array([cls.index(t) for t in d.y[tr]]); sc = context.LogScaler().fit(X[fit]); out = {}
def ctx(net, cfg, X_, t_):
    g = context.stream_gaps(t_); gid = context.segment(g, cfg); return context.descriptors(g, gid, cfg), (context.embed(net, sc.transform(X_), gid, models.DEV) if net is not None else None), gid
TOL = [float(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else (1, 1e2, 1e3, 1e4, 1e5)
for tol in TOL:
    cfg = context.calibrate(ts, jitter_tol_us=tol); g = context.stream_gaps(ts); gid = context.segment(g, cfg)
    net, vl, ep = context.train_gru(sc.transform(X), gid, fit, va, 42, models.DEV); T, E, _ = ctx(net, cfg, X, ts); M = {}
    for v, A in (('T', np.c_[X, T]), ('TE', np.c_[X, T, E])):
        for nm in ('RF', 'XGB', 'CatBoost'): m = models.make(nm, len(cls), 42); m.fit(A[fit], y[fit], A[va], y[va]); M[(v, nm)] = m
    for sg in (0, 1e2, 1e3, 1e4, 1e5, 1e6):
        res = {}
        for rep in range(1 if sg == 0 else 3):
            X2, t2, ix = noise.jitter(X, ts, np.random.RandomState(rep), sg) if sg else (X, ts, np.arange(len(ts))); T2, E2, g2 = ctx(net, cfg, X2, t2); k = va[ix]
            for (v, nm), m in M.items():
                A = np.c_[X2, T2] if v == 'T' else np.c_[X2, T2, E2]; res.setdefault((v, nm), []).append(100 * f1_score(y[ix][k], m.proba(A[k]).argmax(1), average='macro'))
        o = {'%s/%s' % q: round(float(np.mean(z)), 2) for q, z in res.items()}; out['%g|%g' % (tol, sg)] = o
        print('delta %7g us  jitter %8g us  segments %5d |' % (tol, sg, g2.max() + 1), o, 'mean %.2f' % np.mean(list(o.values())), flush=True)
json.dump(out, open(paths.RESULTS + 'selection/delta_dev_%s.json' % ('_'.join('%g' % t for t in TOL)), 'w'), indent=1)
