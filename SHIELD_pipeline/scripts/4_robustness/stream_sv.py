"""What does the detector see?  The trained MAIN system is run on
  partition : the stream of the test partition only (primary protocol; flows of other scenarios that belong to training are missing), and
  continuous: every flow in time order, as a running sensor sees it. Only test flows are scored. Labels are never an input.
In the continuous stream the first test flows of a scenario follow training flows of the same scenario. The embargo removes every test flow
that has such a flow among its last W-1 predecessors or in its current segment; both streams are scored on the same remaining flows.
usage: stream.py <ds,...> [seed]"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, infer, numpy as np, json, os, sys
assert os.path.exists(paths.FROZEN); SD = int(sys.argv[2]) if len(sys.argv) > 2 else 42; f = paths.RESULTS + 'robustness/stream_sv.json'; out = json.load(open(f)) if os.path.exists(f) else {}
for n in sys.argv[1].split(','):
    D = infer.Deployed(n, seed=SD, tag="_sv"); r = D.run; d = D.d; te, tr = r.te, r.tr; N = len(d.y); ist = np.zeros(N, bool); ist[tr] = True; K = Y.F['K']; W = Y.F['W']
    SY = {'S|1': ('S', 1, 'SV'), 'TE|1': ('TE', 1, 'SV'), 'S|SV': ('S', K, 'SV'), 'S|MI': ('S', K, 'MI'), 'S+TE|SV': ('S+TE', K, 'SV'), 'S+TE|MI': ('S+TE', K, 'MI'), 'S+TE+Q|HV': ('S+TE+Q', K, 'HV'), 'S+TE+Q|SV': ('S+TE+Q', K, 'SV'), 'S+TE+Q|MI': ('S+TE+Q', K, 'MI')}
    KS = {(p, k): Y.keys(r, p, k) for p, k, _ in SY.values()}; sq = {m: ("FLAT","W50",m) for m in Y.SEQ if ("FLAT","W50",m) in r.M}; allk = set(k for q in KS.values() for v in q.values() for k in v) | set(sq.values())
    need = set(k[1] for k in allk); V = D.views(d.X, d.ts, need); P = {}
    for k in sorted(allk):
        if k[1].startswith('W'): import torch, seqnets; m = D.load(k); P[k] = seqnets.proba(m[0], V['Z'], torch.tensor(seqnets.windows(N, m[1])[te], device=infer.DEV))
        else: P[k] = D.load(k).proba(V[k[1]][te])
    gid = V['gid']; seen = np.zeros(N, bool)
    for i in te:
        lo = max(0, i - W + 1); g = gid[i]; j = i - 1
        while lo > 0 and gid[lo - 1] == g: lo -= 1
        seen[i] = bool(np.any(ist[lo:i] & (d.scenario[lo:i] == d.scenario[i])))
    keep50 = np.array([not np.any(ist[max(0, i - W + 1):i] & (d.scenario[max(0, i - W + 1):i] == d.scenario[i])) for i in te]); keep = ~seen[te]; y = r.y['test']; o = dict(n=int(len(te)), n_embargo_window=int(keep50.sum()), n_embargo_window_segment=int(keep.sum()), systems={})
    def sc(p, m): return {k: round(v, 3) for k, v in anal.metrics(y[m], p[m], d.benign).items()}
    al = np.ones(len(te), bool)
    for s, (pool, kk, me) in SY.items():
        mi = Y.F['mi'] if me == 'MI' else {}; a = Y.hier(r, pool, kk, me); b, _ = D.predict(KS[(pool, kk)], None, None, me, Y.F['routing'], Y.F['rel'], P=P, **mi); o['systems'][s] = {q: dict(partition=sc(a, m), continuous=sc(b, m)) for q, m in (('all', al), ('embargo', keep50), ('embargo_seg', keep)) if m.sum() > 50}
    for m_, k in sq.items():
        a = r.flat(k); b = r.M[k]['cls'][P[k].argmax(1)].astype(object); o['systems']['seq|' + m_] = {q: dict(partition=sc(a, m), continuous=sc(b, m)) for q, m in (('all', al), ('embargo', keep50), ('embargo_seg', keep)) if m.sum() > 50}
    out['%s|%d' % (n, SD)] = o; json.dump(out, open(f, 'w'), indent=1); print('==', n, SD, {k: v for k, v in o.items() if k != 'systems'})
    for s, v in o['systems'].items(): print('  %-16s ' % s + ' | '.join('%s: partition %.2f/%.2f continuous %.2f/%.2f' % (q, z['partition']['acc'], z['partition']['f1'], z['continuous']['acc'], z['continuous']['f1']) for q, z in v.items()), flush=True)
