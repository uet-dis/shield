"""Forward-chained expert statistics. For a target partition, the experts are ranked and their per-class reliability is estimated on
expanding-window folds that lie INSIDE the training partition of the target:
  MAIN            -> EW folds 1..3 (test blocks end at 4/6 of each scenario, MAIN trains on 70 %)
  EW / EWX fold k -> folds 1..k-1 of the same protocol (their test blocks are training blocks of fold k)
Only predictions on blocks that follow the training blocks of the respective expert are counted."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import functools, numpy as np, anal
from sklearn.metrics import f1_score
def folds(proto, fold): return ('ew', (1, 2, 3)) if proto == 'main' else (proto, tuple(range(1, fold))) if proto in ('ew', 'ewx') else (proto, ())
@functools.lru_cache(None)
def stats(name, proto, j, refit):
    r = anal.Run(name, proto, j, 42, refit=refit); o = {}
    for k, m in r.M.items():
        p = anal.probs_of(name)[k[0]]; R = p['rows'][r.te]; t = p['target'][r.te][R]; C = m['cls']; q = C[m['test'][R].argmax(1)]
        o[k] = dict(n=np.array([(q == c).sum() for c in C], float), ok=np.array([((q == c) & (t == c)).sum() for c in C], float), f1=f1_score(t.astype(str), q.astype(str), labels=sorted(set(t)), average='macro'))
    return o
def collect(r, refit):
    """expert -> (mean macro-F1 over the forward folds, claims, correct claims); {} when no earlier fold exists."""
    pr, js = folds(r.protocol, r.fold); S = [stats(r.name, pr, j, refit) for j in js]; o = {}
    if not S: return o
    for k in r.M:
        z = [s[k] for s in S if k in s]
        if z: o[k] = (float(np.mean([a['f1'] for a in z])), sum(a['n'] for a in z), sum(a['ok'] for a in z))
    return o
