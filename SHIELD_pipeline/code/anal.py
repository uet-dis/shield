"""Offline analysis from stored probabilities: fusion, hierarchical decoding, metrics."""
import os, glob, json, numpy as np, itertools, functools
import data
from sklearn.metrics import f1_score, confusion_matrix
CACHE = data.ROOT + 'SHIELD_pipeline/cache/'
EPS = 1e-9
TREES = ['ET', 'RF', 'XGB', 'CatBoost', 'LightGBM']
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frozen.json')
REFIT = json.load(open(_f)).get('refit', 'refit') if os.path.exists(_f) else 'refit'
LEARNERS = ['ET', 'RF', 'XGB', 'CatBoost', 'LightGBM', 'MLP', 'TabNet', 'FTT']

@functools.lru_cache(None)
def ds(name): return data.load(name)

@functools.lru_cache(None)
def probs_of(name): return {p['name']: p for p in data.problems(ds(name))}

# ------------------------------------------------------------------ metrics
def metrics(y, p, benign):
    L = np.unique(np.concatenate([y.astype(str), p.astype(str)])); cm = confusion_matrix(y.astype(str), p.astype(str), labels=L).astype(float)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp; tn = cm.sum() - tp - fp - fn
    sup = cm.sum(1) > 0; f1 = 2 * tp / np.maximum(2 * tp + fp + fn, EPS); b = y == benign
    return dict(acc=100 * tp.sum() / cm.sum(), f1=100 * f1.mean(), dr=100 * (tp[sup] / cm.sum(1)[sup]).mean(), far=100 * (fp / np.maximum(fp + tn, EPS)).mean(),
                bfar=100 * (p[b] != benign).mean(), adr=100 * (p[~b] != benign).mean())

# ------------------------------------------------------------------ fusion. P has shape (K, N, C)
def sv(P, **k): return P.mean(0)

def hv(P, **k):
    K, N, C = P.shape; v = np.zeros((N, C)); a = P.argmax(2)
    for k_ in range(K): v[np.arange(N), a[k_]] += 1
    return v + 1e-3 * P.mean(0)                       # ties are broken by mean probability

MI0 = dict(a=0.4, b=0.4, g=0.2, T=0.1, lam=0.85)
def mi_weights(P, rel=None, a=0.4, b=0.4, g=0.2, T=0.1, lam=0.85):
    """Equations (confidence), (consensus), (agreement), (context), (temperature), (weights) of the paper.
    Disagreement is normalised by its analytical maximum 1 - 1/K, so each record is fused on its own (online)."""
    K, N, C = P.shape
    if K == 1: return np.ones((1, N))
    s = np.sort(P, 2); mar = s[:, :, -1] - s[:, :, -2]
    rk = np.argsort(np.argsort(mar, 0, kind='stable'), 0, kind='stable') / (K - 1.0); conf = 0.5 * mar + 0.5 * rk
    w = mar / (mar.sum(0) + EPS); cons = (w[:, :, None] * P).sum(0); cons = cons / (cons.sum(1, keepdims=True) + EPS)
    M = 0.5 * (P + cons[None]); kl = lambda x, y: (x * np.log((x + EPS) / (y + EPS))).sum(-1)
    agr = 1 - np.clip(0.5 * kl(P, M) + 0.5 * kl(cons[None], M), 0, np.log(2)) / np.log(2)
    if rel is None: ctx = np.ones((K, N))
    elif rel.ndim == 1: ctx = np.repeat(rel[:, None], N, 1)
    else: ctx = np.take_along_axis(rel, P.argmax(2), 1)  # reliability of model k for the class it predicts
    nz = lambda z: z / (z.sum(0) + EPS); raw = a * nz(conf) + b * nz(agr) + g * nz(ctx)
    D = ((P - P.mean(0)) ** 2).sum(2).mean(0) / (1 - 1.0 / K); t = np.maximum(T * (1 - lam * np.clip(D, 0, 1)), 0.1 * T)
    z = (raw - raw.max(0)) / t; e = np.exp(z); return e / e.sum(0)
def mi(P, rel=None, **kw): return (mi_weights(P, rel, **kw)[:, :, None] * P).sum(0)
FUSE = dict(HV=hv, SV=sv, MI=mi)

# ------------------------------------------------------------------ one trained run
class Run:
    def __init__(s, name, protocol='main', fold=0, seed=42, tag='', refit=None):
        refit = refit or REFIT
        s.d = ds(name); s.name = name; s.protocol, s.fold, s.seed, s.refit = protocol, fold, seed, refit; dr = CACHE + '%s/%s%s/f%d_s%d/' % (name, protocol, tag, fold, seed); s.dir = dr
        m = np.load(dr + 'meta.npz'); s.tr, s.te, s.va = m['tr'], m['te'], m['va']; s.vi = s.tr[s.va]; s.M = {}
        for f in glob.glob(dr + '*__*__*.npz'):
            if f.endswith('.tmp.npz'): continue
            p, v, n = os.path.basename(f)[:-4].split('__'); z = np.load(f)
            nr = z['test_norefit'] if 'test_norefit' in z else None; t = z['test']
            if n not in TREES and refit != 'refit':                  # refit policy of the neural experts (frozen.json, key "refit")
                if nr is None: s.no_nr = getattr(s, 'no_nr', []) + [(p, v, n)]
                else: t = nr if refit == 'none' else 0.5 * (t + nr)
            s.M[(p, v, n)] = dict(val=z['val'], test=t, f1=float(z['val_f1']), cls=z['classes'])
        s.y = dict(val=s.d.y[s.vi], test=s.d.y[s.te]); s.l1 = dict(val=s.d.lv1[s.vi], test=s.d.lv1[s.te]); s.l2 = dict(val=s.d.lv2[s.vi], test=s.d.lv2[s.te])
        s.levels = [p for p in probs_of(name) if p != 'FLAT']
    def fcs(s):
        if not hasattr(s, '_fc'):
            import fc; s._fc = fc.collect(s, s.refit)
        return s._fc
    def rank_score(s, q, src='inner'):
        """inner: macro-F1 on the inner validation part; fc: mean macro-F1 over forward-chained folds inside the training partition; both: mean of the two."""
        a = s.M[q]['f1']
        if src == 'inner': return a
        b = s.fcs().get(q); b = a if b is None else b[0]; return b if src == 'fc' else 0.5 * (a + b)
    def pool(s, prob, views, learners=None, src='inner'):
        k = [q for q in s.M if q[0] == prob and q[1] in views and (learners is None or q[2] in learners)]
        return sorted(k, key=lambda q: (-round(s.rank_score(q, src), 6), LEARNERS.index(q[2]) if q[2] in LEARNERS else 99, q[1]))
    def P(s, keys, which): return np.stack([s.M[k][which] for k in keys]).astype(np.float64)
    def half(s):
        """First half (in time) of every scenario inside the inner validation part."""
        if not hasattr(s, '_h'):
            h = np.zeros(len(s.vi), bool); sc = s.d.scenario[s.vi]
            for c in set(sc): i = np.where(sc == c)[0]; h[i[:(len(i) + 1) // 2]] = True
            s._h = h
        return s._h
    def counts(s, k, sub=None):
        """claims and correct claims per class on the inner validation part."""
        p = probs_of(s.name)[k[0]]; R = p['rows'][s.vi]; R = R if sub is None else R & sub; t = p['target'][s.vi][R]; C = s.M[k]['cls']; q = C[s.M[k]['val'][R].argmax(1)]
        return np.array([(q == c).sum() for c in C], float), np.array([((q == c) & (t == c)).sum() for c in C], float)
    def rel(s, keys, kind, sub=None):
        if kind is None: return None
        if kind in ('fc', 'both'):                                  # class-conditional precision at the deployment horizon (forward-chained folds), see fc.py
            out = []
            for k in keys:
                z = s.fcs().get(k); n, ok = (0.0, 0.0) if z is None else z[1:]
                if kind == 'both' or z is None: a, b = s.counts(k, sub); n, ok = n + a, ok + b
                out.append((ok + 1.0) / (n + 2.0))
            return np.array(out)
        if kind == 'f1': return np.array([s.M[k]['f1'] for k in keys])
        p = probs_of(s.name)[keys[0][0]]; R = p['rows'][s.vi]; R = R if sub is None else R & sub; t = p['target'][s.vi][R]; C = s.M[keys[0]]['cls']; out = []
        for k in keys:                                              # smoothed validation precision per predicted class
            q = C[s.M[k]['val'][R].argmax(1)]; out.append([(((q == c) & (t == c)).sum() + 1.0) / ((q == c).sum() + 2.0) for c in C])
        return np.array(out)
    def level(s, prob, keys, which, method='MI', rel='cls', **kw):
        if len(keys) == 1: return s.M[keys[0]][which].astype(np.float64)
        if which == 'val' and method == 'MI' and rel == 'cls':   # cross-fitted reliability: never scored on the rows that produced it
            h = s.half(); P = s.P(keys, which); o = np.zeros(P.shape[1:])
            for m in (h, ~h): o[m] = mi(P[:, m], s.rel(keys, rel, ~m), **kw)
            return o
        return FUSE[method](s.P(keys, which), rel=s.rel(keys, rel) if method == 'MI' else None, **kw)
    def decode(s, Q, which, routing='soft', l1=None, l2=None):
        """Q: level name -> fused probabilities. l1 / l2: optional oracle decisions (arrays)."""
        n = len(s.y[which]); cls1 = list(s.M[[k for k in s.M if k[0] == 'L1'][0]]['cls']); C = lambda p: s.M[[k for k in s.M if k[0] == p][0]]['cls']
        atk = Q['L1'][:, cls1.index('ATTACK')] > 0.5 if l1 is None else l1.astype(bool)
        l3 = [p for p in s.levels if p.startswith('L3_')]
        if len(l3) == 1: lab = C(l3[0])[Q[l3[0]].argmax(1)]
        else:
            pl = list(C('L2')); W = Q['L2'].copy()
            if l2 is not None: W = np.array([[1.0 if l2[i] == q else 0.0 for q in pl] for i in range(n)]); no = W.sum(1) == 0; W[no] = Q['L2'][no]
            if routing == 'hard': W = (W == W.max(1, keepdims=True)).astype(float)
            al = sorted(set(c for p in l3 for c in C(p))); S = np.zeros((n, len(al)))
            for p in l3:
                c = C(p); ix = [al.index(x) for x in c]; S[:, ix] += W[:, [pl.index(p[3:])]] * Q[p]
            lab = np.array(al, dtype=object)[S.argmax(1)]
        return np.where(atk, lab.astype(object), s.d.benign)
    def system(s, views, K=1, method='SV', which='test', routing='soft', learners=None, rel='cls', keys=None, **kw):
        Q = {p: s.level(p, (keys or {}).get(p) or s.pool(p, views, learners)[:K], which, method, rel, **kw) for p in s.levels}
        return s.decode(Q, which, routing)
    def flat(s, key, which='test'): return s.M[key]['cls'][s.M[key][which].argmax(1)].astype(object)
    def score(s, pred, which='test'): return metrics(s.y[which], pred, s.d.benign)
