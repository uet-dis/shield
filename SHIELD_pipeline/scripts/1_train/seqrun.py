"""Sequential and Transformer baselines.
Input of flow i = the last W flows of the same causal stream (static features + log-gap channel). Same partitions,
same inner validation, same class-balanced loss, same refit rule as every other model."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import os, sys, time, argparse, numpy as np
from sklearn.metrics import f1_score          # must precede torch (libstdc++ load order on some systems)
import torch, torch.nn as nn
from copy import deepcopy
ap = argparse.ArgumentParser()
ap.add_argument('--ds', required=True); ap.add_argument('--protocol', default='main'); ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--win', default='10,20,50')
ap.add_argument('--nets', default='LSTM,CNNLSTM,FlowTrans,CNNTrans'); ap.add_argument('--save', type=int, default=0)
ap.add_argument('--probs', default='FLAT'); ap.add_argument('--tol', type=float, default=1000.0); ap.add_argument('--tag', default='')
if __name__ == '__main__': a = ap.parse_args()
from seqnets import *

if __name__ == '__main__':
    OUT = paths.CACHE + '%s/%s%s/f%d_s%d/' % (a.ds, a.protocol, a.tag, a.fold, a.seed); os.makedirs(OUT, exist_ok=True)
    d = data.load(a.ds); tr, te = data.get_split(d, a.protocol, a.fold, a.seed); va = data.inner_val(d, tr); fit = ~va
    if not os.path.exists(OUT + 'meta.npz'): np.savez(OUT + 'meta.npz', tr=tr, te=te, va=va)
    Xtr, Xte = d.X[tr], d.X[te]; keep = Xtr.std(0) > 0; sc = context.LogScaler().fit(Xtr[fit][:, keep]); cfg = context.calibrate(d.ts[tr], jitter_tol_us=a.tol)
    g1, g2 = np.log1p(context.stream_gaps(d.ts[tr]) / cfg.delta_us), np.log1p(context.stream_gaps(d.ts[te]) / cfg.delta_us); gm, gs = g1[fit].mean(), g1[fit].std() + 1e-6
    Ztr = torch.tensor(np.c_[sc.transform(Xtr[:, keep]), (g1 - gm) / gs].astype(np.float32), device=DEV); Zte = torch.tensor(np.c_[sc.transform(Xte[:, keep]), (g2 - gm) / gs].astype(np.float32), device=DEV)
    for P in data.problems(d):
        if a.probs != 'all' and P['name'] not in a.probs.split(','): continue
        cls = P['classes']; enc = {c: i for i, c in enumerate(cls)}; R = P['rows'][tr]; y = np.array([enc.get(t, 0) for t in P['target'][tr]]); nc = len(cls)
        f_, v_, all_ = np.where(fit & R)[0], np.where(va & R)[0], np.where(R)[0]; V = np.where(va)[0]      # context windows always see the whole stream
        if nc < 2 or len(np.unique(y[f_])) < nc: continue
        for n in a.nets.split(','):
            lr = 1e-3 if 'LSTM' in n else 5e-4
            for W in map(int, a.win.split(',')):
                fn = OUT + '%s__W%d__%s.npz' % (P['name'], W, n)
                if os.path.exists(fn): continue
                t0 = time.time(); I = torch.tensor(windows(len(tr), W), device=DEV); J = torch.tensor(windows(len(te), W), device=DEV); st = dict(f=-1, s=None, b=0, e=0); Iv = I[torch.tensor(v_, device=DEV)]
                def cb(net, ep):
                    s = f1_score(y[v_], proba(net, Ztr, Iv).argmax(1), average='macro')
                    if s > st['f']: st.update(f=s, s=deepcopy(net.state_dict()), b=0, e=ep + 1)
                    else: st['b'] += 1
                    return st['b'] >= 15
                net = train(n, Ztr, I, y, f_, nc, W, a.seed, 100, cb, lr); net.load_state_dict(st['s']); pv = proba(net, Ztr, I[torch.tensor(V, device=DEV)]); p0 = proba(net, Zte, J)
                net = train(n, Ztr, I, y, all_, nc, W, a.seed, max(st['e'], 5), lambda *_: False, lr); pt = proba(net, Zte, J)
                np.savez(fn + '.tmp.npz', val=pv, test=pt, test_norefit=p0, classes=np.array(cls, dtype=str), val_f1=st['f'], it=st['e'], sec=time.time() - t0); os.replace(fn + '.tmp.npz', fn)
                if a.save: torch.save(dict(state=net.state_dict(), n=n, W=W, d=Ztr.shape[1], nc=nc), OUT + '%s__W%d__%s.pt' % (P['name'], W, n))
                print('%s %s%s f%d s%d | %-11s %-9s W%-3d valF1 %.4f ep %d %.0fs' % (a.ds, a.protocol, a.tag, a.fold, a.seed, P['name'], n, W, st['f'], st['e'], time.time() - t0), flush=True)
    print('DONE seq', a.ds, a.protocol, a.fold, a.seed, flush=True)
