"""Train the whole pool for one (dataset, protocol, fold, seed) and store probabilities for every row.
All analyses read these files; nothing is selected here on test data (test scores are never printed)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import os, sys, time, json, argparse, numpy as np, joblib
ap = argparse.ArgumentParser()
ap.add_argument('--ds', required=True); ap.add_argument('--protocol', default='main'); ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--part', default='all')      # ctx | trees | dl | all
ap.add_argument('--views', default='S,TE'); ap.add_argument('--probs', default='all'); ap.add_argument('--learners', default='')
ap.add_argument('--tol', type=float, default=1000.0); ap.add_argument('--mode', default='adaptive'); ap.add_argument('--tag', default='')
ap.add_argument('--save', type=int, default=0); ap.add_argument('--tau', type=float, default=0.0)
ap.add_argument('--ts', type=int, default=0)       # 1: the absolute timestamp becomes an input feature (diagnostic for RQ1 only, use with --tag)
a = ap.parse_args()
import data, context, models
from sklearn.metrics import f1_score
OUT = paths.CACHE + '%s/%s%s/f%d_s%d/' % (a.ds, a.protocol, a.tag, a.fold, a.seed)
os.makedirs(OUT, exist_ok=True)
d = data.load(a.ds); tr, te = data.get_split(d, a.protocol, a.fold, a.seed)
va = data.inner_val(d, tr); fit = ~va
Xtr, Xte = d.X[tr].copy(), d.X[te].copy()
med = np.nan_to_num(np.nanmedian(Xtr[fit], 0))                       # imputation and constant removal fitted on training rows only
for A in (Xtr, Xte):
    r, c = np.where(~np.isfinite(A)); A[r, c] = med[c]
keep = Xtr.std(0) > 0; Xtr, Xte = Xtr[:, keep], Xte[:, keep]
if a.ts:
    assert a.tag and a.views == 'S'; t0_ = d.ts[tr].min(); Xtr = np.c_[Xtr, (d.ts[tr] - t0_) / 1e6]; Xte = np.c_[Xte, (d.ts[te] - t0_) / 1e6]

def build_context():
    f = OUT + 'ctx.npz'
    if os.path.exists(f): return np.load(f)
    t0 = time.time(); cfg = context.calibrate(d.ts[tr], jitter_tol_us=a.tol, mode=a.mode)
    if a.tau > 0: cfg.tau_us = a.tau * 1e6
    sc = context.LogScaler().fit(Xtr[fit]); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    gtr, gte = context.stream_gaps(d.ts[tr]), context.stream_gaps(d.ts[te])
    str_, ste = context.segment(gtr, cfg), context.segment(gte, cfg)
    net, vl, ep = context.train_gru(Ztr, str_, fit, va, a.seed, models.DEV)
    z = dict(T_tr=context.descriptors(gtr, str_, cfg), T_te=context.descriptors(gte, ste, cfg),
             E_tr=context.embed(net, Ztr, str_, models.DEV), E_te=context.embed(net, Zte, ste, models.DEV), seg_tr=str_, seg_te=ste)
    np.savez(f + '.tmp.npz', **z); os.replace(f + '.tmp.npz', f)
    joblib.dump(dict(cfg=cfg, scaler=sc, gru={k: v.cpu() for k, v in net.state_dict().items()}, keep=keep, med=med), OUT + 'ctx_model.pkl')
    print('context %s | segments tr %d te %d | gru val %.4f ep %d | %.0fs' % (cfg, str_.max() + 1, ste.max() + 1, vl, ep, time.time() - t0), flush=True)
    return np.load(f)

np.savez(OUT + 'meta.npz', tr=tr, te=te, va=va)
views = a.views.split(','); C = build_context() if (a.part == 'ctx' or any(v != 'S' for v in views)) else None
if a.part == 'ctx': sys.exit()
def view(v, which):
    X = Xtr if which == 'tr' else Xte; L = [X]
    if 'T' in v: L.append(C['T_' + which])
    if 'E' in v: L.append(C['E_' + which])
    return np.concatenate(L, 1).astype(np.float32)
names = a.learners.split(',') if a.learners else (models.TREES if a.part == 'trees' else models.DLS if a.part == 'dl' else models.TREES + models.DLS)
for P in data.problems(d):
    if a.probs != 'all' and P['name'] not in a.probs.split(','): continue
    cls = P['classes']; enc = {c: i for i, c in enumerate(cls)}; nc = len(cls); R = P['rows'][tr]
    y = np.array([enc.get(t, -1) for t in P['target'][tr]]); f_, v_ = fit & R, va & R
    if nc < 2: continue
    for v in views:
        Xa, Xb = view(v, 'tr'), view(v, 'te')
        for nm in names:
            fn = OUT + '%s__%s__%s.npz' % (P['name'], v, nm)
            if os.path.exists(fn): continue
            t0 = time.time(); m = models.make(nm, nc, a.seed); present = np.unique(y[f_])
            if len(present) < nc: print('skip (missing class in fit part)', P['name'], flush=True); continue
            it = m.fit(Xa[f_], y[f_], Xa[v_], y[v_]); pv = m.proba(Xa[va]); pt0 = m.proba(Xb); t1 = time.time()
            s = f1_score(y[v_], pv[v_[va]].argmax(1), average='macro')
            m2 = models.make(nm, nc, a.seed).refit(Xa[R], y[R], it, scale=R.sum() / f_.sum()); pt = m2.proba(Xb)
            np.savez(fn + '.tmp.npz', val=pv.astype(np.float32), test=pt.astype(np.float32), test_norefit=pt0.astype(np.float32),
                     classes=np.array(cls, dtype=str), val_f1=s, it=it, sec=time.time() - t0)
            os.replace(fn + '.tmp.npz', fn)
            if a.save: joblib.dump(m2, OUT + '%s__%s__%s.model' % (P['name'], v, nm), compress=1)
            print('%s %s %s f%d s%d | %-12s %-3s %-9s valF1 %.4f it %4d  fit %.0fs refit %.0fs' % (a.ds, a.protocol, a.tag, a.fold, a.seed, P['name'], v, nm, s, it, t1 - t0, time.time() - t1), flush=True)
print('DONE', a.ds, a.protocol, a.fold, a.seed, a.part, flush=True)
