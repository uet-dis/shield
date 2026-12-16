"""Run a trained system on an arbitrary flow stream (perturbed timestamps, lost flows, interleaved background...).
Nothing is fitted here: scalers, segmentation constants, GRU and learners come from the training partition."""
import os, joblib, numpy as np, anal, context
from sklearn.metrics import f1_score
import torch, seqnets, models
DEV = models.DEV

class Deployed:
    def __init__(s, name, protocol='main', fold=0, seed=42, tag=''):
        s.run = anal.Run(name, protocol, fold, seed, tag); s.d = s.run.d; s.dir = s.run.dir; s.name = name
        c = joblib.load(s.dir + 'ctx_model.pkl'); s.cfg, s.sc, s.keep, s.med = c['cfg'], c['scaler'], c['keep'], c['med']
        s.gru = context.GRUEncoder(int(s.keep.sum())).to(DEV); s.gru.load_state_dict(c['gru']); s.gru.eval(); s.mod = {}
        tr, va = s.run.tr, s.run.va; X = s.d.X[tr]; k = X.std(0) > 0; s.k2 = k; s.sq = context.LogScaler().fit(X[~va][:, k])
        g = np.log1p(context.stream_gaps(s.d.ts[tr]) / s.cfg.delta_us); s.gm, s.gs = g[~va].mean(), g[~va].std() + 1e-6
    def load(s, key):
        if key not in s.mod:
            p, v, n = key
            if v.startswith('W'):
                z = torch.load(s.dir + '%s__%s__%s.pt' % key, map_location=DEV); net = seqnets.make(z['n'], z['d'], z['nc'], z['W']).to(DEV); net.load_state_dict(z['state']); net.eval(); s.mod[key] = (net, z['W'])
            else:
                m = joblib.load(s.dir + '%s__%s__%s.model' % key)
                if hasattr(m, 'net'): m.net.to(DEV).eval()
                s.mod[key] = m
        return s.mod[key]
    def views(s, X, ts, need=('S', 'TE'), gaps=None):
        """X: raw feature rows in arrival order, ts: arrival times in microseconds (non decreasing)."""
        A = X.copy(); r, c = np.where(~np.isfinite(A)); A[r, c] = s.med[c]; B = A[:, s.keep]; g = context.stream_gaps(ts) if gaps is None else gaps; out = dict(S=B)
        if any(v in ('T', 'E', 'TE') for v in need):
            gid = context.segment(g, s.cfg); T = context.descriptors(g, gid, s.cfg); E = context.embed(s.gru, s.sc.transform(B), gid, DEV)
            out.update(T=np.c_[B, T].astype(np.float32), E=np.c_[B, E].astype(np.float32), TE=np.concatenate([B, T, E], 1).astype(np.float32)); out['gid'] = gid
        if any(v.startswith('W') for v in need):
            out['Z'] = torch.tensor(np.c_[s.sq.transform(A[:, s.k2]), (np.log1p(g / s.cfg.delta_us) - s.gm) / s.gs].astype(np.float32), device=DEV)
        return out
    def proba(s, key, V):
        m = s.load(key)
        if key[1].startswith('W'): return seqnets.proba(m[0], V['Z'], torch.tensor(seqnets.windows(len(V['Z']), m[1]), device=DEV))
        return m.proba(V[key[1]])
    def predict(s, keys, X, ts, method='MI', routing='soft', rel='cls', P=None, gaps=None, oracle1=None, oracle2=None, **kw):
        """keys: level -> list of experts. P: optional dict with stored probabilities per key."""
        if P is None:
            V = s.views(X, ts, set(k[1] for q in keys.values() for k in q), gaps); P = {k: s.proba(k, V) for q in keys.values() for k in q}
        Q = {}
        for p, ks in keys.items():
            A = np.stack([P[k] for k in ks]).astype(np.float64)
            Q[p] = A[0] if len(ks) == 1 else anal.FUSE[method](A, rel=s.run.rel(ks, rel) if method == 'MI' else None, **kw)
        return s.decode(Q, len(Q['L1']), routing, oracle1, oracle2), P
    def decode(s, Q, n, routing='soft', l1=None, l2=None):
        r = s.run; old = r.y; r.y = dict(x=np.empty(n)); o = r.decode(Q, 'x', routing, l1, l2); r.y = old; return o

if __name__ == '__main__':      # consistency: stored test probabilities are reproduced from the saved artefacts (no score is read)
    import sys
    for n in sys.argv[1].split(','):
        D = Deployed(n); r = D.run; X, ts = D.d.X[r.te], D.d.ts[r.te]
        ks = [k for k in r.M if os.path.exists(D.dir + '%s__%s__%s.model' % k) or os.path.exists(D.dir + '%s__%s__%s.pt' % k)]
        V = D.views(X, ts, ('S', 'TE', 'W10')); bad = []
        for k in ks:
            e = np.abs(D.proba(k, V) - r.M[k]['test']).max()
            if e > 2e-2: bad.append((k, float(e)))
        print(n, 'checked', len(ks), 'experts; mismatches', bad, flush=True)
