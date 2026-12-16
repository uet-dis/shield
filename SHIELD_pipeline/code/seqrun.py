"""Sequential and Transformer baselines.
Input of flow i = the last W flows of the same causal stream (static features + log-gap channel). Same partitions,
same inner validation, same class-balanced loss, same refit rule as every other model."""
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
import data, context
DEV = torch.device(os.environ.get('SHIELD_DEV', 'cuda'))

class LSTM(nn.Module):
    def __init__(s, d, nc, W, h=128):
        super().__init__(); s.r = nn.LSTM(d, h, 2, batch_first=True, dropout=0.2); s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(h, nc))
    def forward(s, x, m): return s.f(s.r(x)[0][:, -1])

class CNNLSTM(nn.Module):
    def __init__(s, d, nc, W, c=128, h=128):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(d, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(0.2))
        s.r = nn.LSTM(c, h, 1, batch_first=True); s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(h, nc))
    def forward(s, x, m): return s.f(s.r(s.c(x.transpose(1, 2)).transpose(1, 2))[0][:, -1])

class Enc(nn.Module):
    """Transformer encoder over the flow window; the state of the last flow is classified."""
    def __init__(s, d, nc, W, dm=128, heads=4, layers=2, conv=False):
        super().__init__(); s.conv = conv
        s.e = nn.Linear(d, dm) if not conv else nn.Sequential(nn.Conv1d(d, dm, 3, padding=1), nn.BatchNorm1d(dm), nn.ReLU())
        s.p = nn.Parameter(torch.zeros(1, W, dm)); nn.init.normal_(s.p, std=0.02)
        l = nn.TransformerEncoderLayer(dm, heads, dm * 2, 0.2, 'gelu', batch_first=True, norm_first=True)
        s.t = nn.TransformerEncoder(l, layers, enable_nested_tensor=False); s.f = nn.Sequential(nn.LayerNorm(dm), nn.Dropout(0.2), nn.Linear(dm, nc))
    def forward(s, x, m):
        z = s.e(x) if not s.conv else s.e(x.transpose(1, 2)).transpose(1, 2)
        return s.f(s.t(z + s.p, src_key_padding_mask=m)[:, -1])

def make(n, d, nc, W):
    return dict(LSTM=lambda: LSTM(d, nc, W), CNNLSTM=lambda: CNNLSTM(d, nc, W), FlowTrans=lambda: Enc(d, nc, W), CNNTrans=lambda: Enc(d, nc, W, conv=True))[n]()

def windows(n, W):
    i = np.arange(n)[:, None] + np.arange(-W + 1, 1)[None]; return i     # negative = padding

def batch(Z, idx):
    m = idx < 0; x = Z[idx.clamp(min=0)]; x[m] = 0; return x, m

def proba(net, Z, idx, bs=1024):
    net.eval(); o = []
    with torch.no_grad():
        for k in range(0, len(idx), bs): x, m = batch(Z, idx[k:k + bs]); o.append(torch.softmax(net(x, m), 1).cpu().numpy())
    return np.concatenate(o)

def train(n, Z, idx, y, rows, nc, W, seed, epochs, on_epoch, lr):
    torch.manual_seed(seed); net = make(n, Z.shape[1], nc, W).to(DEV); g = torch.Generator(device=DEV); g.manual_seed(seed)
    cc = np.bincount(y[rows], minlength=nc).astype(float); cw = 1 / np.maximum(cc, 1); cw = cw / cw.sum() * nc
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEV)); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=lr * 0.01); R = torch.tensor(rows, device=DEV); yt = torch.tensor(y, device=DEV)
    for ep in range(epochs):
        net.train(); p = R[torch.randperm(len(R), generator=g, device=DEV)]
        for k in range(0, len(p), 256):
            b = p[k:k + 256]
            if len(b) < 2: continue
            x, m = batch(Z, idx[b]); opt.zero_grad(); crit(net(x, m), yt[b]).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step()
        if on_epoch(net, ep): break
    return net

if __name__ == '__main__':
    OUT = data.ROOT + 'SHIELD_pipeline/cache/%s/%s%s/f%d_s%d/' % (a.ds, a.protocol, a.tag, a.fold, a.seed); os.makedirs(OUT, exist_ok=True)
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
