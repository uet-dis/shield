"""Paired tests between two prediction vectors of the same flows."""
import numpy as np, anal
from scipy import stats as S

def mcnemar(y, a, b):
    """Exact two-sided McNemar test. Returns (only a correct, only b correct, p)."""
    ca, cb = a == y, b == y; n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum()); n = n10 + n01
    return n10, n01, 1.0 if n == 0 else float(S.binom_test(min(n10, n01), n, 0.5))

def boot(y, a, b, B=10000, seed=0):
    """Paired bootstrap of macro-F1(a) - macro-F1(b) in percentage points: (difference, lo, hi, two-sided p)."""
    rng = np.random.RandomState(seed); L = np.unique(np.r_[y.astype(str), a.astype(str), b.astype(str)]); C = len(L); e = {c: i for i, c in enumerate(L)}
    Y, A, D = [np.array([e[str(t)] for t in v]) for v in (y, a, b)]; code = Y * C * C + A * C + D; u, cnt = np.unique(code, return_counts=True)
    uy, ua, ub = u // (C * C), (u // C) % C, u % C; cy = np.eye(C)[uy]; ca, cb = np.eye(C)[ua], np.eye(C)[ub]
    def f1(w, cp):
        tp = w @ (cy * cp); return np.where((w @ cy + w @ cp) > 0, 2 * tp / np.maximum(w @ cy + w @ cp, 1e-9), np.nan)
    pres = np.isin(np.arange(C), np.unique(Y)); w0 = cnt[None].astype(float); g = lambda w, cp: 100 * np.nanmean(np.where(pres[None], f1(w, cp), np.nan), 1)
    d0 = (g(w0, ca) - g(w0, cb))[0]; W = rng.multinomial(len(y), cnt / cnt.sum(), B).astype(float); d = g(W, ca) - g(W, cb)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean()); return float(d0), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(min(1, max(p, 1.0 / B)))

def wilcoxon(x):
    x = np.asarray(x, float); x = x[np.abs(x) > 1e-12]
    return 1.0 if len(x) < 1 else float(S.wilcoxon(x, zero_method='wilcox', mode='exact' if len(x) <= 25 else 'approx').pvalue)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); r = np.empty(m); c = 0
    for i, j in enumerate(o): c = max(c, (m - i) * p[j]); r[j] = min(1, c)
    return r

def tost(x, margin):
    """Equivalence of paired differences within +-margin (percentage points), t-based. Returns the larger one-sided p."""
    x = np.asarray(x, float); n = len(x); s = x.std(ddof=1) / np.sqrt(n) + 1e-12
    return float(max(1 - S.t.cdf((x.mean() + margin) / s, n - 1), S.t.cdf((x.mean() - margin) / s, n - 1)))
