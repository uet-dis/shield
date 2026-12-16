"""Perturbations of a flow stream. Each function returns (X, ts, idx): rows in arrival order, arrival time in microseconds,
and the original row index (-1 for injected background). Training data are never touched."""
import numpy as np
import re

def _sort(X, t, idx):
    t = np.maximum(t, 0); o = np.argsort(t, kind='stable'); return X[o], t[o].astype('int64'), idx[o]

def jitter(X, ts, rng, sigma_us):                      # one-way delay variation, independent per flow, arrival order may change
    return _sort(X, ts + np.abs(rng.normal(0, sigma_us, len(ts))), np.arange(len(ts)))

def spikes(X, ts, rng, size_us, p=0.05):               # sporadic latency spikes (congestion, retransmission)
    h = rng.rand(len(ts)) < p; return _sort(X, ts + h * rng.exponential(size_us, len(ts)), np.arange(len(ts)))

def congestion(X, ts, rng, size_us, p=0.01):           # queueing: after a spike the following flows leave the queue together
    t = ts.astype(float).copy(); start = np.where(rng.rand(len(ts)) < p)[0]
    for s in start:
        end = ts[s] + rng.exponential(size_us); k = s
        while k < len(ts) and ts[k] < end: t[k] = max(t[k], end); k += 1
    return _sort(X, t, np.arange(len(ts)))

def rounding(X, ts, rng, res_us, shuffle=False):
    t = (ts // int(res_us)) * int(res_us); idx = np.arange(len(ts))
    if shuffle: o = np.lexsort((rng.rand(len(ts)), t)); return X[o], t[o], idx[o]
    return _sort(X, t, idx)

def loss(X, ts, rng, p):
    k = np.where(rng.rand(len(ts)) >= p)[0]; return X[k], ts[k], k

def interleave(X, ts, rng, B, ratio, tb=None):
    """Insert `ratio` background flows per flow. B: pool of benign rows. Times: next to randomly chosen stream positions."""
    n = int(ratio * len(ts)); i = rng.randint(0, len(ts) - 1, n); g = np.clip(ts[i + 1] - ts[i], 0, 60e6)
    t = ts[i] + rng.rand(n) * g; R = B[rng.randint(0, len(B), n)]
    return _sort(np.concatenate([X, R]), np.concatenate([ts, t]), np.concatenate([np.arange(len(ts)), -np.ones(n, int)]))

_n = lambda s: re.sub(r'[^a-z]', '', s.lower())
def packet_jitter(X, feats, rng, sigma_us):
    """Propagate packet-level jitter into the CICFlowMeter timing statistics (microseconds) of each flow."""
    X = X.copy().astype(np.float64); f = [_n(c) for c in feats]; ix = {c: i for i, c in enumerate(f)}; n = len(X); z = lambda: rng.normal(0, 1, n) * np.sqrt(2) * sigma_us
    dur = X[:, ix['flowduration']].copy(); live = dur > 0; nd = np.where(live, np.maximum(dur + z(), 1.0), dur); X[:, ix['flowduration']] = nd; r = np.where(live, dur / np.maximum(nd, 1.0), 1.0)
    for c in ('flowbytess', 'flowpacketss', 'flowpktss', 'flowbytss', 'fwdpacketss', 'bwdpacketss', 'fwdpktss', 'bwdpktss'):
        if c in ix: X[:, ix[c]] *= r
    for p in ('flow', 'fwd', 'bwd'):
        g = {k: ix[q] for k, q in (('tot', p + 'iattotal'), ('tot2', p + 'iattot'), ('mean', p + 'iatmean'), ('std', p + 'iatstd'), ('max', p + 'iatmax'), ('min', p + 'iatmin')) if q in ix}
        on = X[:, g['max']] > 0 if 'max' in g else np.zeros(n, bool)
        for k in ('tot', 'tot2'):
            if k in g: t = X[:, g[k]].copy(); X[:, g[k]] = np.where(on, np.maximum(t + z(), 0), t)
        if 'mean' in g: t = X[:, g['mean']].copy(); X[:, g['mean']] = np.where(on, t * (1 / np.maximum(r, 1e-9) if p == 'flow' else 1), t)
        if 'std' in g: t = X[:, g['std']].copy(); X[:, g['std']] = np.where(t > 0, np.sqrt(t ** 2 + 2 * sigma_us ** 2), t)
        if 'max' in g: t = X[:, g['max']].copy(); X[:, g['max']] = np.where(on, t + np.abs(z()), t)
        if 'min' in g: t = X[:, g['min']].copy(); X[:, g['min']] = np.where(on, np.abs(t + z()), t)
    return X.astype(np.float32)
