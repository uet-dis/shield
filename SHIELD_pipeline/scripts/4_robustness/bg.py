"""Traffic that the curated CIC-Modbus-2023 subset leaves out: background flows recorded on the attack days, interleaved with the attacks.
A: the MAIN system (seed 42) as trained for the paper, applied to the interleaved stream.  B: the same pipeline retrained with background of 23-24 March.
Test background: blocks of consecutive flows of 25-29 March. Nothing is tuned."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, data, numpy as np, pandas as pd, json, os, sys
assert os.path.exists(paths.FROZEN); K, RT, MI = Y.F['K'], Y.F['routing'], Y.F['mi']
B = anal.ds('cicbg'); tr, te = data.split_main(B); X, ts, y, bg, b = B.X[te], B.ts[te], B.y[te], B.bg[te], B.benign; day = pd.to_datetime(ts, unit='us').strftime('%m%d')
out = dict(n_test=int(len(te)), n_background_test=int(bg.sum()), n_background_train=int(B.bg[tr].sum()), n_attack_test=int((y != b).sum()), n_curated_benign_test=int(((y == b) & ~bg).sum()), systems={})
def rep(p):
    a = y != b; m = anal.metrics(y, p, b); o = {k: round(v, 3) for k, v in m.items()}; o.update(fp_background=int((p[bg] != b).sum()), bfar_background=100 * float((p[bg] != b).mean()), bfar_curated=100 * float((p[~bg & ~a] != b).mean()), adr_interleaved=100 * float((p[a] != b).mean()),
             acc_attack_type=100 * float((p[a] == y[a]).mean()), bfar_background_per_day={d: 100 * float((p[bg & (day == d)] != b).mean()) for d in sorted(set(day[bg]))}, alerts_on_background={c: int(n) for c, n in zip(*np.unique(p[bg & (p != b)].astype(str), return_counts=True))})
    ied = np.isin(day, ['0325', '0326', '0327', '0328', '0329']) & a; o['adr_attack_days'] = 100 * float((p[ied] != b).mean()) if ied.any() else None; o['acc_attack_type_attack_days'] = 100 * float((p[ied] == y[ied]).mean()) if ied.any() else None; return o
part = sys.argv[1] if len(sys.argv) > 1 else 'AB'
f = paths.RESULTS + 'robustness/background.json'; old = json.load(open(f)) if os.path.exists(f) else None
if old: out['systems'] = old['systems']; out.update({k: v for k, v in old.items() if k not in out})
if 'A' in part:
    import infer
    D = infer.Deployed('cic'); r = D.run
    for pool in ('S', 'S+TE', 'S+TE+Q'):
        p, _ = D.predict(Y.keys(r, pool, K), X, ts, 'MI', RT, Y.F['rel'], **MI); out['systems']['A|MI|' + pool] = rep(p); print('A', pool, out['systems']['A|MI|' + pool], flush=True)
if 'B' in part:
    r = anal.Run('cicbg', 'main', 0, 42); assert np.array_equal(r.te, te)
    for pool in ('S', 'S+TE', 'S+TE+Q'):
        if any(sum(k[0] == p and k[1] == v for k in r.M) < (4 if v[0] == 'W' else 7) for p in ['FLAT'] + r.levels for v in Y.views(pool)): print('experts of pool', pool, 'incomplete, skipped'); continue
        for m in ('SV', 'MI'): out['systems']['B|%s|%s' % (m, pool)] = rep(Y.hier(r, pool, K, m)); print('B', m, pool, out['systems']['B|%s|%s' % (m, pool)], flush=True)
    for n in Y.SEQ:
        k = ('FLAT', Y.Q(), n)
        if k in r.M: out['systems']['B|seq|' + n] = rep(r.flat(k))
    for n in anal.LEARNERS:
        k = ('FLAT', 'S', n)
        if k in r.M: out['systems']['B|flat|' + n] = rep(r.flat(k))
if 'R' in part:                                             # rate of background flows in the raw capture (headroom for the throughput figures)
    q = pd.read_pickle(paths.CACHE + 'cic_background.pkl'); q = q[q['_win']]; s = (q['_ts'].values // 1_000_000); u, c = np.unique(s, return_counts=True); dd = pd.to_datetime(u, unit='s').strftime('%m%d'); out['rate'] = {d: dict(flows=int(c[dd == d].sum()), per_s_mean=float(c[dd == d].mean()), per_s_p99=float(np.percentile(c[dd == d], 99)), per_s_max=int(c[dd == d].max())) for d in sorted(set(dd))}; print(out['rate'])
json.dump(out, open(f, 'w'), indent=1)
