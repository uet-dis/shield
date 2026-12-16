"""The eight base learners of the paper, with one interface: fit(selection) -> best_iter, refit(full, best_iter)."""
import os, warnings, numpy as np, torch, torch.nn as nn
from copy import deepcopy
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore')

NJ = int(os.environ.get('SHIELD_NJ', '12'))
DEV = torch.device(os.environ.get('SHIELD_DEV', 'cuda' if torch.cuda.is_available() else 'cpu'))
TREES = ['ET', 'RF', 'XGB', 'CatBoost', 'LightGBM']
DLS = ['MLP', 'TabNet', 'FTT']

class MLP(nn.Module):
    def __init__(self, d, nc, hid=(256, 128), drop=0.3):
        super().__init__(); L = []; p = d
        for h in hid: L += [nn.Linear(p, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]; p = h
        L.append(nn.Linear(p, nc)); self.net = nn.Sequential(*L)
    def forward(self, x): return self.net(x)

class TabNet(nn.Module):
    def __init__(self, d, nc, steps=3, hid=128, drop=0.2):
        super().__init__(); self.n = steps; self.bn = nn.BatchNorm1d(d); self.sh = nn.Linear(d, hid)
        self.st = nn.ModuleList([nn.Sequential(nn.Linear(hid, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(drop)) for _ in range(steps)])
        self.at = nn.ModuleList([nn.Sequential(nn.Linear(hid, d), nn.BatchNorm1d(d)) for _ in range(steps)])
        self.f = nn.Linear(hid, nc)
    def forward(self, x):
        x = self.bn(x); pr = torch.ones_like(x); ag = torch.zeros(x.size(0), self.f.in_features, device=x.device)
        for i in range(self.n):
            a = pr * torch.softmax(self.at[i](ag if i > 0 else self.sh(x)), -1); pr = pr * (1 - a)
            ag = ag + self.st[i](torch.relu(self.sh(a * x)))
        return self.f(ag)

class FTT(nn.Module):
    def __init__(self, d, nc, dm=64, heads=4, layers=2, drop=0.2):
        super().__init__(); self.e = nn.Linear(1, dm); self.cls = nn.Parameter(torch.randn(1, 1, dm))
        self.pos = nn.Parameter(torch.randn(1, d + 1, dm)); self.ln = nn.LayerNorm(dm)
        l = nn.TransformerEncoderLayer(dm, heads, dm * 4, drop, 'gelu', batch_first=True)
        self.tr = nn.TransformerEncoder(l, layers); self.h = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, nc))
    def forward(self, x):
        t = torch.cat([self.cls.expand(x.size(0), -1, -1), self.e(x.unsqueeze(-1))], 1)
        return self.h(self.tr(self.ln(t + self.pos))[:, 0])

def _net(name, d, nc):
    return dict(MLP=MLP, TabNet=TabNet, FTT=FTT)[name](d, nc)

def _epochs(net, X, y, nc, seed, epochs, lr, bs, amp, on_epoch):
    """Shared training loop. Data lives on the GPU; the loss is class balanced."""
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    cc = np.bincount(y, minlength=nc).astype(float); cw = 1 / np.maximum(cc, 1); cw = cw / cw.sum() * nc
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEV))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=lr * 0.01)
    sc = torch.cuda.amp.GradScaler(enabled=amp); Xt = torch.tensor(X, device=DEV); yt = torch.tensor(y, device=DEV, dtype=torch.long)
    n = len(y)
    for ep in range(epochs):
        net.train(); p = torch.randperm(n, generator=g, device=DEV)
        for i in range(0, n, bs):
            b = p[i:i + bs]
            if len(b) < 2: continue
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp): loss = crit(net(Xt[b]), yt[b])
            sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update()
        sch.step(); net.eval()
        if on_epoch(ep): break

def net_proba(net, X, bs=2048):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(net(torch.tensor(X[i:i + bs], device=DEV)).float(), 1).cpu().numpy())
    return np.concatenate(out)

class DLModel:
    def __init__(self, name, nc, seed): self.name, self.nc, self.seed = name, nc, seed
    def fit(self, X, y, Xv, yv, patience=25):
        torch.manual_seed(self.seed); self.sc = StandardScaler().fit(X); Z = self.sc.transform(X).astype(np.float32); V = self.sc.transform(Xv).astype(np.float32)
        net = _net(self.name, X.shape[1], self.nc).to(DEV); st = dict(f=-1, s=None, b=0, e=0)
        def cb(ep):
            f = f1_score(yv, net_proba(net, V).argmax(1), average='macro')
            if f > st['f']: st.update(f=f, s=deepcopy(net.state_dict()), b=0, e=ep + 1)
            else: st['b'] += 1
            return st['b'] >= patience
        _epochs(net, Z, y, self.nc, self.seed, 200, 1e-3, 256, self.name == 'FTT', cb)
        net.load_state_dict(st['s']); self.net = net; return st['e']
    def refit(self, X, y, it, scale=1.0):
        torch.manual_seed(self.seed); self.sc = StandardScaler().fit(X); Z = self.sc.transform(X).astype(np.float32)
        self.net = _net(self.name, X.shape[1], self.nc).to(DEV)
        _epochs(self.net, Z, y, self.nc, self.seed, max(it, 5), 1e-3, 256, self.name == 'FTT', lambda ep: False); return self
    def proba(self, X): return net_proba(self.net, self.sc.transform(X).astype(np.float32))

class TreeModel:
    def __init__(self, name, nc, seed): self.name, self.nc, self.seed = name, nc, seed
    def _make(self, n):
        nc, s = self.nc, self.seed
        if self.name == 'ET': return ExtraTreesClassifier(600, class_weight='balanced', n_jobs=NJ, random_state=s)
        if self.name == 'RF': return RandomForestClassifier(600, class_weight='balanced', n_jobs=NJ, random_state=s)
        if self.name == 'XGB':
            from xgboost import XGBClassifier
            k = dict(objective='binary:logistic', eval_metric='logloss') if nc == 2 else dict(objective='multi:softprob', eval_metric='mlogloss')
            return XGBClassifier(n_estimators=n, learning_rate=0.05, max_depth=6, tree_method='hist', random_state=s, n_jobs=NJ, **k)
        if self.name == 'CatBoost':
            from catboost import CatBoostClassifier
            return CatBoostClassifier(iterations=n, learning_rate=0.05, depth=6, loss_function='Logloss' if nc == 2 else 'MultiClass',
                                      auto_class_weights='Balanced', random_seed=s, verbose=0, thread_count=NJ, allow_writing_files=False)
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=n, learning_rate=0.05, max_depth=6, class_weight='balanced',
                              objective='binary' if nc == 2 else 'multiclass', random_state=s, n_jobs=NJ)
    def fit(self, X, y, Xv, yv):
        m = self._make(5000); self.m = m
        if self.name in ('ET', 'RF'): m.fit(X, y); return 0
        if self.name == 'XGB':
            m.set_params(early_stopping_rounds=50); m.fit(X, y, sample_weight=compute_sample_weight('balanced', y), eval_set=[(Xv, yv)], verbose=False)
            return int(m.best_iteration) + 1
        if self.name == 'CatBoost':
            m.fit(X, y, eval_set=(Xv, yv), early_stopping_rounds=50); return int(m.get_best_iteration()) + 1
        import lightgbm as lgb
        m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]); return int(m.best_iteration_)
    def refit(self, X, y, it, scale=1.0):
        m = self._make(max(10, int(np.ceil(it * scale)))); self.m = m
        if self.name == 'XGB': m.fit(X, y, sample_weight=compute_sample_weight('balanced', y), verbose=False)
        else: m.fit(X, y)
        return self
    def proba(self, X): return np.asarray(self.m.predict_proba(X), dtype=np.float32)

def make(name, nc, seed):
    return TreeModel(name, nc, seed) if name in TREES else DLModel(name, nc, seed)
