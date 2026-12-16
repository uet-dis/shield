"""Error propagation through the hierarchy. Reads test partitions: run only after frozen.json exists."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, numpy as np, json, sys, os
assert os.path.exists(paths.FROZEN)
EPS = [0, .02, .05, .10, .20, .30, .50]
SV = Y.F['pool']; K = Y.F['K']; M = Y.F['method']
def one(name, proto, fold, seed):
    r = anal.Run(name, proto, fold, seed); w = 'test'; y, l1, l2 = r.y[w], r.l1[w], r.l2[w]; k = Y.keys(r, SV, K); b = r.d.benign
    L = {p: r.level(p, k[p], w, M, Y.F['rel'], **(Y.F['mi'] if M == 'MI' else {})) for p in r.levels}; o = {}
    sc = lambda p: {q: round(v, 3) for q, v in r.score(p, w).items()}
    soft, hard = r.decode(L, w, 'soft'), r.decode(L, w, 'hard')
    c1 = list(r.M[k['L1'][0]]['cls']); a1 = L['L1'][:, c1.index('ATTACK')] > .5; ok1 = a1 == (l1 == 1); atk = l1 == 1
    o['final'] = dict(soft=sc(soft), hard=sc(hard), oracle_L1=sc(r.decode(L, w, 'soft', l1=l1)), oracle_L2=sc(r.decode(L, w, 'soft', l2=l2)), oracle_L1L2=sc(r.decode(L, w, 'soft', l1=l1, l2=l2)))
    o['acc_L1'] = 100 * ok1.mean(); P = soft if Y.F['routing'] == 'soft' else hard; wrong = P != y; o['n'] = int(len(y)); o['errors'] = int(wrong.sum())
    has2 = 'L2' in L
    if has2:
        c2 = r.M[k['L2'][0]]['cls']; p2 = c2[L['L2'].argmax(1)]; ok2 = p2 == l2; g = atk & a1
        o['acc_L2_attacks'] = 100 * ok2[g].mean(); o['acc_L3_given_L2_ok'] = 100 * (P[g & ok2] == y[g & ok2]).mean(); bad = g & ~ok2; o['n_L2_wrong'] = int(bad.sum())
        for nm, q in (('soft', soft), ('hard', hard)): o['recovered_given_L2_wrong_' + nm] = 100 * (q[bad] == y[bad]).mean() if bad.any() else None
    else: ok2 = np.ones(len(y), bool); g = atk & a1; o['acc_L3_given_L1_ok'] = 100 * (P[g] == y[g]).mean()
    o['budget'] = dict(L1_false_alarm=int((wrong & ~atk).sum()), L1_miss=int((wrong & atk & ~a1).sum()), L2=int((wrong & atk & a1 & ~ok2).sum()), L3=int((wrong & atk & a1 & ok2).sum()))
    if has2:                                                    # controlled corruption of the context decision
        o['inject'] = {}; C = len(c2); i_true = np.array([list(c2).index(v) if v in c2 else 0 for v in l2])
        for e in EPS:
            S = {'soft': [], 'hard': []}
            for t in range(10):
                rng = np.random.RandomState(1000 * t + int(100 * e)); hit = np.where(rng.rand(len(y)) < e)[0]; q = L['L2'].copy(); top = q[hit].argmax(1); oth = (top + rng.randint(1, C, len(hit))) % C
                q[hit, top], q[hit, oth] = L['L2'][hit, oth], L['L2'][hit, top]; LL = dict(L); LL['L2'] = q
                for rt in S: S[rt].append(r.score(r.decode(LL, w, rt), w)['f1'])
            o['inject'][e] = {rt: [float(np.mean(v)), float(np.std(v))] for rt, v in S.items()}
    o['inject_L1'] = {}                                         # corruption of the first decision, both directions
    for e in EPS:
        v = []
        for t in range(10):
            rng = np.random.RandomState(77 * t + int(100 * e)); a = a1.copy(); h = rng.rand(len(y)) < e; a[h] = ~a[h]; v.append(r.score(r.decode(L, w, Y.F['routing'], l1=a.astype(int)), w)['f1'])
        o['inject_L1'][e] = [float(np.mean(v)), float(np.std(v))]
    return o
if __name__ == '__main__':
    out = {}
    for n in ('cic', 'dnp3', 'iec'):
        for proto, fs in (('main', [(0, s) for s in (42, 43, 44, 45, 46)]), ('ew', [(f, 42) for f in (1, 2, 3, 4, 5)])) + ((('ewx', [(f, 42) for f in (1, 2, 3, 4, 5)]),) if n == 'cic' else ()):
            for f, s in fs:
                if not Y.complete(Y.run_dir(n, proto, f, s), n): print('incomplete', n, proto, f, s); continue
                out['%s|%s|%d|%d' % (n, proto, f, s)] = one(n, proto, f, s)
    json.dump(out, open(paths.RESULTS + 'main/errprop.json', 'w'), indent=1)
    for k, v in out.items(): print(k, {q: (round(z, 2) if isinstance(z, float) else z) for q, z in v.items() if q not in ('final', 'inject', 'inject_L1')}, {a: b['f1'] for a, b in v['final'].items()})
