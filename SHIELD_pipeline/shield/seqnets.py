"""Sequence and Transformer networks over windows of the causal flow stream (trained by the seqrun script in scripts/1_train, used by infer)."""
import os, sys, time, argparse, numpy as np
from sklearn.metrics import f1_score          # must precede torch (libstdc++ load order on some systems)
import torch, torch.nn as nn
from copy import deepcopy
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
