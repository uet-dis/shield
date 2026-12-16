"""Test evaluation of every system on every trained run. First script that reads test labels: refuses to run before frozen.json exists.
usage: report.py <protocols>   -> results/predictions/<ds>_<protocol>_f<fold>_s<seed>.npz (predictions) and results/main/scores.json"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, numpy as np, json, os, sys, glob
assert os.path.exists(paths.FROZEN); os.makedirs(paths.RESULTS + 'predictions', exist_ok=True)
f = paths.RESULTS + 'main/scores.json'; S = json.load(open(f)) if os.path.exists(f) else {}; want = (sys.argv[1] if len(sys.argv) > 1 else 'main,ew,ewx,random').split(','); only = sys.argv[2].split(',') if len(sys.argv) > 2 else ['cic', 'dnp3', 'iec']
for name in only:
    for proto in want:
        for dr in sorted(glob.glob(anal.CACHE + '%s/%s/f*_s*/' % (name, proto))):
            fo, se = [int(x[1:]) for x in os.path.basename(dr[:-1]).split('_')]; key = '%s|%s|%d|%d' % (name, proto, fo, se)
            if not Y.complete(dr, name): print('incomplete', key); continue
            r = anal.Run(name, proto, fo, se); P = Y.catalogue(r); cls = np.array(sorted(set(r.y['test']) | set(x for p in P.values() for x in p)), dtype=str); ix = {c: i for i, c in enumerate(cls)}; enc = lambda v: np.array([ix[str(t)] for t in v], np.int16)
            S[key] = {k: r.score(p) for k, p in P.items()}
            S[key]['_sel'] = {p: ['%s/%s %.4f' % (q[2], q[1], r.M[q]['f1']) for q in r.pool(p, Y.views('S+TE+Q'), Y.EXPERTS, Y.F['rank'])[:Y.F['K']]] for p in ['FLAT'] + r.levels}
            S[key]['_seqwin'] = {n: Y.seq_best(r, n)[1] for n in Y.SEQ}
            np.savez_compressed(paths.RESULTS + 'predictions/%s_%s_f%d_s%d.npz' % (name, proto, fo, se), y=enc(r.y['test']), classes=cls, te=r.te, **{k.replace('/', '@'): enc(p) for k, p in P.items()}); print('ok', key, flush=True); json.dump(S, open(f, 'w'))
