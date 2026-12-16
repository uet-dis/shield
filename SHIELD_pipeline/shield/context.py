"""Causal temporal context: calibrated streaming segmentation, gap descriptors, GRU encoder."""
import numpy as np, torch, torch.nn as nn
from collections import deque

EPS = 1e-9
N_BINS = 20; LOG_MIN = -10.0; LOG_MAX = 10.0

def stream_gaps(ts):
    g = np.zeros(len(ts), dtype=np.float64)
    g[1:] = np.diff(ts.astype(np.float64))
    return np.maximum(g, 0.0)

class CtxCfg:
    """tau_us: hard boundary; delta_us: timing resolution used inside log(1 + gap/delta)."""
    def __init__(self, tau_us, delta_us=1.0, W=10, wmin=5, wmax=20, max_len=500, adaptive=True, mode='adaptive', fixed_len=20):
        self.__dict__.update(locals()); del self.__dict__['self']
    def __repr__(self):
        return 'tau=%.4gs delta=%.4gs W=%d mode=%s' % (self.tau_us / 1e6, self.delta_us / 1e6, self.W, self.mode)

def calibrate(ts_train, jitter_tol_us=1.0, **kw):
    """Boundary = Tukey upper fence of the positive log gaps of the training stream (no labels, no test data).
    delta = max(timestamp resolution, tolerated jitter)."""
    g = stream_gaps(np.sort(ts_train))[1:]; p = g[g > 0]
    q1, q3 = np.percentile(np.log(p), [25, 75])
    res = np.percentile(p, 0.1)                      # effective timestamp resolution
    res = 1e6 if np.all(p % 1e6 == 0) else max(1.0, min(res, 1.0))
    return CtxCfg(tau_us=float(np.exp(q3 + 1.5 * (q3 - q1))), delta_us=float(max(res, jitter_tol_us)), **kw)

def _ent(h):
    p = h / (h.sum() + EPS); p = p[p > 0]
    return -np.sum(p * np.log2(p + EPS))

def _bin(x):
    r = (np.log(max(x, EPS)) - LOG_MIN) / (LOG_MAX - LOG_MIN)
    return int(min(max(r, 0.0), 1.0) * (N_BINS - 1))

def segment(gaps, c):
    """Streaming segmentation. Uses only the current and past gaps. Returns segment id per record."""
    n = len(gaps); gid = np.zeros(n, dtype=np.int64)
    if n == 0: return gid
    if c.mode == 'none':
        return gid
    if c.mode == 'fixed':
        return np.arange(n) // c.fixed_len
    u = np.maximum(gaps / c.delta_us, EPS)
    tau = c.tau_us
    win, lwin = deque(), deque(); h = np.zeros(N_BINS); lh = np.zeros(N_BINS)
    cur, size = 0, 1
    def fresh():
        win.clear(); lwin.clear(); h[:] = 0; lh[:] = 0
        return dict(v=0, pe=0.0, se=0.0, pm=None, pd=None, da=0.0, w=c.W)
    s = fresh()
    for i in range(1, n):
        if gaps[i] > tau or size >= c.max_len:
            cur += 1; size = 1; gid[i] = cur; s = fresh(); continue
        if c.mode == 'hard':
            size += 1; gid[i] = cur; continue
        g = u[i]
        win.append(g); lwin.append(g); b = _bin(g); h[b] += 1; lh[b] += 1
        while len(win) > s['w']:
            o = _bin(win.popleft()); h[o] = max(0, h[o] - 1)
        while len(lwin) > s['w'] * 3:
            o = _bin(lwin.popleft()); lh[o] = max(0, lh[o] - 1)
        a = np.fromiter(win, float); med = np.median(a); mad = max(np.median(np.abs(a - med)), EPS)
        e = _ent(h); le = _ent(lh); s['se'] = 0.3 * e + 0.7 * s['se']
        inc = s['se'] - s['pe']; dl = e - le; r = s['se'] / (np.log2(N_BINS) + EPS)
        s['w'] = int(np.clip(c.wmax - r * (c.wmax - c.wmin), c.wmin, c.wmax)); dlt = 0.15 * (1 + r)
        rate = abs(g - med) / (mad + EPS) > 2.5
        ms = (abs(med - s['pm']) / (s['pd'] + EPS)) if s['pm'] is not None else 0.0
        shift = ms > 2.0
        s['da'] = 0.9 * s['da'] + ms; dacc = s['da'] > 10.0
        lag = (g > med * 6.0) and (inc < 0.03) and not shift
        if not lag:
            k = int(rate and inc > dlt) + int(shift) + int(dl > dlt) + int(dacc)
            s['v'] = s['v'] + 1 if k >= 2 else max(0, s['v'] - 1)
        danger = size > 200 and (dacc or dl > dlt)
        if (s['v'] >= 5 or danger) and size >= 5:
            cur += 1; size = 1; gid[i] = cur; s = fresh(); continue
        size += 1; gid[i] = cur
        s['pe'] = s['se']; s['pm'] = med; s['pd'] = mad
    return gid

def descriptors(gaps, gid, c):
    """8 causal descriptors of g = log(1 + gap/delta) over the last W records of the segment."""
    n = len(gaps); g = np.log1p(gaps / c.delta_us); out = np.zeros((n, 8), dtype=np.float32)
    start = 0
    for i in range(n):
        if i > 0 and gid[i] != gid[i - 1]: start = i
        s = max(start, i - c.W + 1); a = g[s:i + 1]; m = a.mean(); sd = a.std()
        out[i] = (g[i], m, sd, a.min(), a.max(), g[i] / (np.median(a) + 1e-3), sd / (m + 1e-3),
                  np.log1p(gaps[s:i + 1].mean() / c.delta_us))
    return out

# ------------------------------------------------------------------ feature scaling for neural encoders
class LogScaler:
    def fit(self, X):
        Z = np.sign(X) * np.log1p(np.abs(X)); self.m = Z.mean(0); self.s = Z.std(0); self.s[self.s < 1e-8] = 1.0
        return self
    def transform(self, X):
        Z = np.sign(X) * np.log1p(np.abs(X))
        return np.clip((Z - self.m) / self.s, -10, 10).astype(np.float32)

class GRUEncoder(nn.Module):
    def __init__(self, d, h=64, layers=2, drop=0.1):
        super().__init__()
        self.gru = nn.GRU(d, h, layers, batch_first=True, dropout=drop)
        self.out = nn.Linear(h, d)
    def forward(self, x):
        z, _ = self.gru(x); return z

def _seg_lists(gid, keep=None):
    cut = np.where(np.diff(gid) != 0)[0] + 1
    segs = np.split(np.arange(len(gid)), cut)
    if keep is not None: segs = [s[keep[s]] for s in segs]
    return segs

def _pad(segs, Z, dev):
    L = np.array([len(s) for s in segs]); x = np.zeros((len(segs), L.max(), Z.shape[1]), np.float32)
    for i, s in enumerate(segs): x[i, :len(s)] = Z[s]
    m = np.arange(L.max())[None] < L[:, None]
    return torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev), L

def train_gru(Z, gid, fit_mask, val_mask, seed, dev, epochs=200, patience=25, bs=32, lr=1e-3):
    """Self-supervised next-record prediction. Labels are never used."""
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    tr = [s for s in _seg_lists(gid, fit_mask) if len(s) >= 2]; va = [s for s in _seg_lists(gid, val_mask) if len(s) >= 2]
    net = GRUEncoder(Z.shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    def loss_of(segs):
        x, m, L = _pad(segs, Z, dev); p = net.out(net(x[:, :-1])); mm = m[:, 1:].float()
        return (((p - x[:, 1:]) ** 2).mean(-1) * mm).sum() / mm.sum(), mm.sum().item()
    best, state, bad = 1e9, None, 0
    vb = [va[i:i + 64] for i in range(0, len(va), 64)]
    for ep in range(epochs):
        net.train(); order = rng.permutation(len(tr))
        for i in range(0, len(tr), bs):
            l, _ = loss_of([tr[j] for j in order[i:i + bs]]); opt.zero_grad(); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step(); net.eval()
        with torch.no_grad():
            r = [loss_of(b) for b in vb]; v = sum(a.item() * n for a, n in r) / max(sum(n for _, n in r), 1)
        if v < best: best, state, bad = v, {k: t.detach().clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval()
    return net, best, ep + 1

def embed(net, Z, gid, dev, bs=64):
    out = np.zeros((len(Z), net.gru.hidden_size), np.float32); segs = _seg_lists(gid)
    order = np.argsort([len(s) for s in segs]); net.eval()
    with torch.no_grad():
        for i in range(0, len(segs), bs):
            b = [segs[j] for j in order[i:i + bs]]; x, _, L = _pad(b, Z, dev); z = net(x).cpu().numpy()
            for k, s in enumerate(b): out[s] = z[k, :len(s)]
    return out
