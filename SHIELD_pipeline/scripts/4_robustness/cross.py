"""Transfer between protocols. Level-1 decision (benign / attack) on the flow features shared by the three exporters.
zero-shot: no target flow is seen; +align: unlabelled quantile alignment; few-shot: the earliest p % of every target training scenario."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import data, re, numpy as np, json, itertools
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
import models
def canon(c):
    c = c.lower().replace('/', '_').replace(' ', '_')
    for a, b in (('total_length_of_fwd_packet', 'totlen_fwd_pkts'), ('total_length_of_bwd_packet', 'totlen_bwd_pkts'), ('total_fwd_packet', 'tot_fwd_pkts'), ('total_bwd_packets', 'tot_bwd_pkts'), ('average_packet_size', 'pkt_size_avg'),
                 ('segment_size_avg', 'seg_size_avg'), ('fwd_init_win_bytes', 'init_fwd_win_byts'), ('bwd_init_win_bytes', 'init_bwd_win_byts'), ('packet_bulk', 'pkts_b'), ('bytes_bulk', 'byts_b'), ('bulk_rate', 'blk_rate'),
                 ('packets', 'pkts'), ('packet', 'pkt'), ('length', 'len'), ('bytes', 'byts'), ('count', 'cnt'), ('variance', 'var'), ('iat_total', 'iat_tot'), ('cwe', 'cwr')): c = c.replace(a, b)
    return c
D = {n: data.load(n) for n in ('cic', 'dnp3', 'iec')}; C = {n: [canon(f) for f in d.feats] for n, d in D.items()}; F = sorted(set(C['cic']) & set(C['dnp3']) & set(C['iec'])); print(len(F), 'shared features', F)
X = {n: np.nan_to_num(d.X[:, [C[n].index(f) for f in F]]) for n, d in D.items()}; Y = {n: d.lv1 for n, d in D.items()}; S = {n: data.split_main(d) for n, d in D.items()}
def qmap(A, ref): return np.stack([np.searchsorted(np.sort(ref[:, j]), A[:, j], side='right') / (len(ref) + 1.0) for j in range(A.shape[1])], 1).astype(np.float32)
def rep(y, p):
    h = p > .5; b = y == 0; return dict(f1=100 * f1_score(y, h, average='macro'), bacc=100 * balanced_accuracy_score(y, h), auc=100 * roc_auc_score(y, p), adr=100 * h[~b].mean(), bfar=100 * h[b].mean())
L = ['ET', 'RF', 'XGB', 'CatBoost', 'LightGBM']
def fitp(Xs, ys, Xt, seed=42):                                                       # mean of the five tree learners, fixed size (no target information)
    P = []
    for nm in L:
        m = models.TreeModel(nm, 2, seed); m.refit(Xs, ys, 300); P.append(m.proba(Xt)[:, 1])
    return np.mean(P, 0)
def early(n, p):
    d = D[n]; tr = S[n][0]; o = []
    for s in sorted(set(d.scenario[tr])): i = tr[d.scenario[tr] == s]; o.append(i[:max(1, int(np.ceil(len(i) * p)))])
    return np.sort(np.concatenate(o))
out = {}
for t in D:
    tr, te = S[t]; yt = Y[t][te]; src = [s for s in D if s != t]; print('== target', t, 'attack share in test %.2f' % yt.mean())
    out[t] = {'in-domain': rep(yt, fitp(X[t][tr], Y[t][tr], X[t][te]))}
    for name, ss in [(s, [s]) for s in src] + [('+'.join(src), src)]:
        Xs, ys = np.concatenate([X[s][S[s][0]] for s in ss]), np.concatenate([Y[s][S[s][0]] for s in ss]); out[t]['zero-shot %s' % name] = rep(yt, fitp(Xs, ys, X[t][te]))
        Qs = np.concatenate([qmap(X[s][S[s][0]], X[s][S[s][0]]) for s in ss]); out[t]['zero-shot+align %s' % name] = rep(yt, fitp(Qs, ys, qmap(X[t][te], X[t][tr])))
    Xs, ys = np.concatenate([X[s][S[s][0]] for s in src]), np.concatenate([Y[s][S[s][0]] for s in src])
    for p in (.01, .02, .05, .10, .20):
        i = early(t, p); w = max(1, int(round(len(Xs) / len(i)))); out[t]['few-shot %g%% target only (n=%d)' % (100 * p, len(i))] = rep(yt, fitp(X[t][i], Y[t][i], X[t][te])) if len(set(Y[t][i])) == 2 else None
        out[t]['few-shot %g%% source+target (n=%d)' % (100 * p, len(i))] = rep(yt, fitp(np.concatenate([Xs, np.repeat(X[t][i], w, 0)]), np.r_[ys, np.repeat(Y[t][i], w)], X[t][te]))
    for k, v in out[t].items(): print('  %-45s' % k, {a: round(b, 1) for a, b in v.items()} if v else None, flush=True)
json.dump(dict(features=F, results=out), open(paths.RESULTS + 'robustness/cross.json', 'w'), indent=1)
