"""Record-by-record execution of SHIELD: the same arithmetic as the batch code, with constant memory per stream."""
import numpy as np, torch, time
from collections import deque
import context as C, anal

class Stream:
    """Incremental version of context.segment + context.descriptors (equivalence is checked in deploy.py)."""
    def __init__(s, cfg): s.c = cfg; s.n = 0; s.gid = 0; s.size = 0; s.last = None; s._fresh(); s.g = deque(maxlen=cfg.W); s.raw = deque(maxlen=cfg.W)
    def _fresh(s): s.win = deque(); s.lwin = deque(); s.h = np.zeros(C.N_BINS); s.lh = np.zeros(C.N_BINS); s.v = 0; s.pe = s.se = s.da = 0.0; s.pm = s.pd = None; s.w = s.c.W
    def push(s, t):
        c = s.c; gap = 0.0 if s.last is None else max(float(t - s.last), 0.0); s.last = t; new = False
        if s.n == 0: s.size = 1
        elif c.mode == 'none': s.size += 1
        elif gap > c.tau_us or s.size >= c.max_len: new = True
        elif c.mode == 'hard': s.size += 1
        else:
            g = max(gap / c.delta_us, C.EPS); s.win.append(g); s.lwin.append(g); b = C._bin(g); s.h[b] += 1; s.lh[b] += 1
            while len(s.win) > s.w: o = C._bin(s.win.popleft()); s.h[o] = max(0, s.h[o] - 1)
            while len(s.lwin) > s.w * 3: o = C._bin(s.lwin.popleft()); s.lh[o] = max(0, s.lh[o] - 1)
            a = np.fromiter(s.win, float); med = np.median(a); mad = max(np.median(np.abs(a - med)), C.EPS); e = C._ent(s.h); le = C._ent(s.lh); s.se = 0.3 * e + 0.7 * s.se
            inc = s.se - s.pe; dl = e - le; r = s.se / (np.log2(C.N_BINS) + C.EPS); s.w = int(np.clip(c.wmax - r * (c.wmax - c.wmin), c.wmin, c.wmax)); dlt = 0.15 * (1 + r)
            rate = abs(g - med) / (mad + C.EPS) > 2.5; ms = (abs(med - s.pm) / (s.pd + C.EPS)) if s.pm is not None else 0.0; shift = ms > 2.0; s.da = 0.9 * s.da + ms; dacc = s.da > 10.0
            if not ((g > med * 6.0) and (inc < 0.03) and not shift):
                k = int(rate and inc > dlt) + int(shift) + int(dl > dlt) + int(dacc); s.v = s.v + 1 if k >= 2 else max(0, s.v - 1)
            if (s.v >= 5 or (s.size > 200 and (dacc or dl > dlt))) and s.size >= 5: new = True
            else: s.size += 1; s.pe = s.se; s.pm = med; s.pd = mad
        if new: s.gid += 1; s.size = 1; s._fresh(); s.g.clear(); s.raw.clear()
        s.n += 1; lg = np.log1p(gap / c.delta_us); s.g.append(lg); s.raw.append(gap); a = np.fromiter(s.g, float); m = a.mean(); sd = a.std()
        return new or s.n == 1, np.array([lg, m, sd, a.min(), a.max(), lg / (np.median(a) + 1e-3), sd / (m + 1e-3), np.log1p(np.fromiter(s.raw, float).mean() / c.delta_us)], np.float32), gap

class OnlineShield:
    def __init__(s, D, keys, method, mi, rel, routing, dev='cpu', prune=0.01):
        s.D, s.keys, s.method, s.mi, s.routing, s.dev, s.prune = D, keys, method, mi, routing, torch.device(dev), prune; r = D.run
        s.st = Stream(D.cfg); s.h = None; s.gru = D.gru.to(s.dev).eval(); s.rel = {p: r.rel(k, rel) if method == 'MI' and len(k) > 1 else None for p, k in keys.items()}
        s.Wmax = max([int(k[1][1:]) for q in keys.values() for k in q if k[1].startswith('W')] or [1]); s.buf = None; s.cls = {p: r.M[k[0]]['cls'] for p, k in keys.items()}
        for q in keys.values():
            for k in q:
                m = D.load(k)
                if k[1].startswith('W'): m[0].to(s.dev)
                elif hasattr(m, 'net'): m.net.to(s.dev)
                else:
                    for a in ('n_jobs', 'nthread'):
                        if hasattr(m.m, a) and m.name in ('ET', 'RF', 'XGB', 'LightGBM'): m.m.set_params(n_jobs=1); break
    def expert(s, k, V):
        m = s.D.load(k)
        if k[1].startswith('W'):
            W = m[1]; Z = s.buf[:, -W:]; pad = s.pad[:, -W:]
            return torch.softmax(m[0](Z, pad), 1).cpu().numpy()
        X = V[k[1]]
        if hasattr(m, 'net'): return torch.softmax(m.net(torch.from_numpy(m.sc.transform(X).astype(np.float32)).to(s.dev)).float(), 1).cpu().numpy()
        if m.name == 'XGB': return np.asarray(m.m.predict_proba(X))
        if m.name == 'CatBoost': return np.atleast_2d(m.m.predict_proba(X, thread_count=1))
        return m.m.predict_proba(X)
    def level(s, p, V):
        k = s.keys[p]; P = np.stack([s.expert(q, V) for q in k]).astype(np.float64); t = time.perf_counter()
        o = P[0] if len(k) == 1 else anal.FUSE[s.method](P, rel=s.rel[p], **(s.mi if s.method == 'MI' else {})); s.t_fuse += time.perf_counter() - t; return o[0]
    @torch.no_grad()
    def step(s, x, ts):
        D = s.D; T = {}; s.t_fuse = 0.0; t0 = time.perf_counter(); x = np.where(np.isfinite(x), x, D.med_full if hasattr(D, 'med_full') else 0.0)[None]; b = x[:, D.keep]
        new, d, gap = s.st.push(ts); t1 = time.perf_counter(); z = torch.from_numpy(D.sc.transform(b)).to(s.dev); e, s.h = s.gru.gru(z[None], None if new else s.h); E = e[0].cpu().numpy(); t2 = time.perf_counter()
        q = torch.from_numpy(np.c_[D.sq.transform(x[:, D.k2]), [[(np.log1p(gap / D.cfg.delta_us) - D.gm) / D.gs]]].astype(np.float32)).to(s.dev)[None]
        if s.buf is None: s.buf = torch.zeros(1, s.Wmax, q.shape[2], device=s.dev); s.pad = torch.ones(1, s.Wmax, dtype=torch.bool, device=s.dev)
        s.buf = torch.cat([s.buf[:, 1:], q], 1); s.pad = torch.cat([s.pad[:, 1:], torch.zeros(1, 1, dtype=torch.bool, device=s.dev)], 1)
        V = dict(S=b.astype(np.float32), T=np.c_[b, d[None]].astype(np.float32), E=np.c_[b, E].astype(np.float32), TE=np.concatenate([b, d[None], E], 1).astype(np.float32)); t3 = time.perf_counter()
        p1 = s.level('L1', V); atk = p1[list(s.cls['L1']).index('ATTACK')] > .5; t4 = time.perf_counter(); lab = D.run.d.benign
        if atk:
            l3 = [p for p in s.keys if p.startswith('L3_')]
            if len(l3) == 1: lab = s.cls[l3[0]][s.level(l3[0], V).argmax()]
            else:
                w = s.level('L2', V); S = {}
                w = (w == w.max()).astype(float) if s.routing == 'hard' else w
                for p in l3:
                    wp = w[list(s.cls['L2']).index(p[3:])]
                    if wp < s.prune: continue                  # a specialist with a negligible route weight is not evaluated
                    for c, v in zip(s.cls[p], s.level(p, V)): S[c] = S.get(c, 0) + wp * v
                lab = max(S, key=S.get)
        t5 = time.perf_counter(); return lab, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, s.t_fuse, t5 - t0)
