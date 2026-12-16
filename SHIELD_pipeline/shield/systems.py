"""Every system that appears in the paper, built from stored experts. Selection uses inner-validation scores only."""
import json, os, numpy as np, anal
SEQ = ['LSTM', 'CNNLSTM', 'FlowTrans', 'CNNTrans']
F = dict(K=5, W=50, routing='soft', rel='cls', rank='inner', exclude=['FTT'], mi={})                     # overwritten by frozen.json
import paths; _f = paths.FROZEN
if os.path.exists(_f): F.update(json.load(open(_f)))

EXPERTS = [l for l in anal.LEARNERS + SEQ if l not in F['exclude']]        # FT-Transformer is a baseline only (cost; decided on validation)
def Q(W=None): return 'W%d' % (W or F['W'])
VIEWS = {'S': ('S',), 'T': ('T',), 'E': ('E',), 'TE': ('TE',), 'S+TE': ('S', 'TE'), 'S+Q': ('S', 'Q'), 'TE+Q': ('TE', 'Q'), 'S+TE+Q': ('S', 'TE', 'Q'), 'Q': ('Q',), 'S+T': ('S', 'T'), 'S+E': ('S', 'E')}
def views(v): return tuple(Q() if x == 'Q' else x for x in VIEWS[v])

def keys(r, v, K, probs=None, learners=None, rank=None):
    """level -> top-K experts of the pool v (ranked by training-partition macro-F1)."""
    return {p: r.pool(p, views(v), learners or EXPERTS, rank or F['rank'])[:K] for p in (probs or r.levels)}

def hier(r, v, K, method, which='test', routing=None, rel=None, l1=None, l2=None, learners=None, rank=None, **kw):
    k = keys(r, v, K, learners=learners, rank=rank); mi = dict(F['mi']); mi.update(kw)
    L = {p: r.level(p, k[p], which, method, rel if rel is not None else F['rel'], **(mi if method == 'MI' else {})) for p in r.levels}
    return r.decode(L, which, routing or F['routing'], l1, l2)

def flat(r, v, K, method, which='test', learners=None, rel=None, rank=None, **kw):
    k = r.pool('FLAT', views(v), learners or EXPERTS, rank or F['rank'])[:K]; mi = dict(F['mi']); mi.update(kw)
    P = r.level('FLAT', k, which, method, rel if rel is not None else F['rel'], **(mi if method == 'MI' else {})); return r.M[k[0]]['cls'][P.argmax(1)].astype(object)

# window of the flat sequence baselines: best inner-validation macro-F1 among 10, 20, 50 on MAIN, seed 42; the same window is used for every seed and fold
SEQWIN = dict(dnp3=dict(LSTM=10, CNNLSTM=20, FlowTrans=10, CNNTrans=50), iec=dict(LSTM=50, CNNLSTM=50, FlowTrans=50, CNNTrans=50), cic=dict(LSTM=50, CNNLSTM=10, FlowTrans=20, CNNTrans=10))
def seq_best(r, net):
    k = ('FLAT', 'W%d' % SEQWIN.get(r.name, {}).get(net, 50), net); return k if k in r.M else ('FLAT', 'W50', net)

OLD = dict(a=.4, b=.4, g=.2, T=.1, lam=.85)                                   # fixed MI setting, reference of the equivalence test in sig.py (Series 1 notebooks use .45/.45/.1, T=.3)
SIG = {'conf': dict(a=1, b=0, g=0), 'agr': dict(a=0, b=1, g=0), 'ctx': dict(a=0, b=0, g=1)}
def catalogue(r, which='test'):
    """name -> predictions."""
    o = {}; K = F['K']; has = set(k[1] for k in r.M); U = 'S+TE+Q'
    for n in anal.LEARNERS: o['flat/S/' + n] = r.flat(('FLAT', 'S', n), which)
    for n in SEQ: o['seq/' + n] = r.flat(seq_best(r, n), which)
    for v in ('S', 'TE', 'Q') + (('T', 'E') if 'T' in has and 'E' in has else ()):
        try: o['flat1/' + v] = flat(r, v, 1, 'SV', which); o['hier1/' + v] = hier(r, v, 1, 'SV', which)
        except (IndexError, KeyError, ValueError): pass          # views T and E are stored for the flat problem of seed 42 only
    o['flat1/BEST'] = flat(r, U, 1, 'SV', which); o['hier1/BEST'] = hier(r, U, 1, 'SV', which)
    for v in ('S', 'TE', 'S+TE', 'Q', 'S+Q', 'TE+Q', U):
        for m in ('HV', 'SV', 'MI'): o['flat%s/%s' % (m, v)] = flat(r, v, K, m, which); o['hier%s/%s' % (m, v)] = hier(r, v, K, m, which)
    for v in ('S+TE', U): o['hierMIold/' + v] = hier(r, v, K, 'MI', which, **OLD)
    for q, w in SIG.items(): o['hierMI_%s/%s' % (q, U)] = hier(r, U, K, 'MI', which, **w)
    o['hierMI_global/' + U] = hier(r, U, K, 'MI', which, rel='f1'); o['hierMI_hard/' + U] = hier(r, U, K, 'MI', which, routing='hard'); o['hier1_hard/S'] = hier(r, 'S', 1, 'SV', which, routing='hard')
    return o

def complete(dr, name):
    """True if every expert and baseline of a run is stored."""
    for p in anal.probs_of(name):
        for v in ('S', 'TE'):
            for l in anal.LEARNERS:
                if l in F['exclude'] and (p, v) != ('FLAT', 'S'): continue
                if not os.path.exists(dr + '%s__%s__%s.npz' % (p, v, l)): return False
        for l in SEQ:
            if not os.path.exists(dr + '%s__%s__%s.npz' % (p, Q(), l)): return False
    proto = os.path.basename(os.path.dirname(dr[:-1])); return proto == 'random' or all(os.path.exists(dr + 'FLAT__W%d__%s.npz' % (w, l)) for l, w in SEQWIN.get(name, {}).items())
def run_dir(name, proto, fold, seed): return anal.CACHE + '%s/%s/f%d_s%d/' % (name, proto, fold, seed)
