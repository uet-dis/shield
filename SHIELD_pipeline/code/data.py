"""Dataset adapters. Every dataset is returned as one time-ordered table with the same fields."""
import os, numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')) + '/'          # repository root

class DS:
    pass

def _finish(name, df, feats, y, lv1, lv2, scenario, session, orig):
    ts = df['_t'].values.astype('datetime64[us]').astype('int64')
    order = np.argsort(ts, kind='stable')
    d = DS(); d.name = name; d.feats = list(feats)
    X = df[feats].apply(pd.to_numeric, errors='coerce').values.astype(np.float64)
    X[~np.isfinite(X)] = np.nan
    d.X = X[order].astype(np.float32); d.ts = ts[order]
    d.y = np.asarray(y, dtype=object)[order]; d.lv1 = np.asarray(lv1).astype(int)[order]
    d.lv2 = np.asarray(lv2, dtype=object)[order]
    d.scenario = np.asarray(scenario, dtype=object)[order]; d.session = np.asarray(session, dtype=object)[order]
    d.orig = np.asarray(orig, dtype=object)[order] if orig is not None else None
    d.benign = d.y[d.lv1 == 0][0]
    return d

def load_cic():
    p = ROOT + 'CICModbus2023_shield/data/'
    a = pd.read_csv(p + 'train_final_cleaned.csv'); b = pd.read_csv(p + 'test_final_cleaned.csv')
    a['_o'] = 'train'; b['_o'] = 'test'
    df = pd.concat([a, b], ignore_index=True); df['_t'] = pd.to_datetime(df['Timestamp'])
    feats = [c for c in a.columns if c not in ('Timestamp', 'Label', 'Label_lv1', 'Label_lv2', 'Flow_ID', '_o')]
    day = df['_t'].dt.strftime('%m%d')
    sc = df['Label'] + '|' + df['Label_lv2'] + '|' + day
    return _finish('cic', df, feats, df['Label'], (df['Label_lv1'] != 'BENIGN').astype(int), df['Label_lv2'],
                   sc, df['Label'] + '|' + df['Label_lv2'], df['_o'])

def load_dnp3():
    p = ROOT + 'DNP3_shield/data/'
    a = pd.read_csv(p + 'dnp3_train_70_time_order.csv'); b = pd.read_csv(p + 'dnp3_test_30_time_order.csv')
    a['_o'] = 'train'; b['_o'] = 'test'
    df = pd.concat([a, b], ignore_index=True); df['_t'] = pd.to_datetime(df['Timestamp'])
    feats = [c for c in a.columns if c not in ('Timestamp', 'Label', 'lv1', 'Protocol', 'Flow_ID', '_o')]
    atk = (df['Label'] != 'NORMAL').astype(int)
    return _finish('dnp3', df, feats, df['Label'], atk, np.where(atk == 1, 'ALL', 'NORMAL'), df['Label'], df['Label'], df['_o'])

def load_dnp3pub():
    """DNP3 as published: 11 classes and the partition shipped with the data set (5,126 / 2,200 flows). Comparison with the literature only."""
    p = ROOT + 'DNP3_shield/data/'; a = pd.read_csv(p + 'CICFlowMeter_Training_Balanced.csv'); b = pd.read_csv(p + 'CICFlowMeter_Testing_Balanced.csv'); a['_o'] = 'train'; b['_o'] = 'test'
    df = pd.concat([a, b], ignore_index=True); df['_t'] = pd.to_datetime(df['Timestamp'].astype(str), format='%d/%m/%Y %I:%M:%S %p')
    feats = [c for c in a.columns if not c.startswith('Unnamed') and c not in ('Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Protocol', 'Timestamp', 'Label', '_o')]; atk = (df['Label'] != 'NORMAL').astype(int)
    d = _finish('dnp3pub', df, feats, df['Label'], atk, np.where(atk == 1, 'ALL', 'NORMAL'), df['Label'], df['Label'], df['_o']); d.published = d.orig; return d

def load_iec():
    p = ROOT + 'IEC104_shield/data/'
    a = pd.read_csv(p + 'iec104_CICFLOWMETER_train_final.csv'); b = pd.read_csv(p + 'iec104_CICFLOWMETER_test_final.csv')
    a['_o'] = 'train'; b['_o'] = 'test'
    df = pd.concat([a, b], ignore_index=True)
    df['_t'] = pd.to_datetime(df['Timestamp'].astype(str), format='%d/%m/%Y %I:%M:%S %p')
    drop = ('Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Protocol', 'Timestamp', 'Label', '_t', '_o')
    feats = [c for c in df.columns if c not in drop]
    atk = (df['Label'] != 'NORMAL').astype(int)
    lv2 = np.where(atk == 0, 'NORMAL', np.where(df['Label'].str.endswith('_DoS'), 'FLOOD', 'COMMAND'))
    d = _finish('iec', df, feats, df['Label'], atk, lv2, df['Label'], df['Label'], None); ts = df['_t'].values.astype('datetime64[us]').astype('int64')
    d.published = df['_o'].values[np.argsort(ts, kind='stable')]; return d          # partition shipped with the data set (400 / 169 flows per class); comparison with the literature only

def load_cicbg(n_train=5600, blocks=20, size=250, seed=0):
    """CIC plus real attack-day background. Background = flows the dataset leaves unlabelled and whose two endpoints are not the
    attacking node of that day (29 March IED campaign, node .5). Training blocks: 23-24 March. Test blocks: 25-29 March.
    Every block is a run of consecutive background flows around an attack flow, so benign and malicious records interleave."""
    d = load_cic(); b = pd.read_pickle(ROOT + 'SHIELD_pipeline/cache/cic_background.pkl'); b = b[b['_win']].reset_index(drop=True)
    day = pd.to_datetime(b['_ts'], unit='us').dt.strftime('%m%d').values; t = b['_ts'].values; rng = np.random.RandomState(seed); pick = []
    att = np.where((d.orig == 'test') & (d.lv2 == 'IED'))[0]; aday = pd.to_datetime(d.ts, unit='us').strftime('%m%d')
    for q in ('0323', '0324', '0325', '0326', '0327', '0328', '0329'):
        J = np.where(day == q)[0]; A = att[aday[att] == q]
        if not len(J) or not len(A): continue
        tr = q in ('0323', '0324'); nb = int(round(n_train / 2 / size)) if tr else blocks; use = np.zeros(len(J), bool)
        for a in rng.choice(A, nb, replace=len(A) < nb):
            c = np.searchsorted(t[J], d.ts[a]); lo = max(0, min(c - size // 2, len(J) - size)); use[lo:lo + size] = True
        pick.append((J[use], 'train' if tr else 'test', q))
    X, ts, o, sc = [d.X], [d.ts], [d.orig], [d.scenario]
    for J, w, q in pick:
        x = b.loc[J, d.feats].apply(pd.to_numeric, errors='coerce').values.astype(np.float64); x[~np.isfinite(x)] = np.nan
        X.append(x.astype(np.float32)); ts.append(t[J]); o.append(np.array([w] * len(J), object)); sc.append(np.array(['BENIGN|BG|' + q] * len(J), object))
    n = sum(len(x) for x in ts) - len(d.ts); ben = np.array([d.benign] * n, object); ts = np.concatenate(ts); k = np.argsort(ts, kind='stable'); e = DS(); e.name = 'cicbg'; e.feats = d.feats
    e.X = np.concatenate(X)[k]; e.ts = ts[k]; e.y = np.r_[d.y, ben][k]; e.lv1 = np.r_[d.lv1, np.zeros(n, int)][k]; e.lv2 = np.r_[d.lv2, np.array([d.lv2[d.lv1 == 0][0]] * n, object)][k]
    e.orig = np.concatenate(o)[k]; e.scenario = np.concatenate(sc)[k]; e.session = e.scenario; e.benign = d.benign; e.bg = np.array(['|BG|' in s for s in e.scenario]); return e

def load_cic1s(seed=0):
    """CIC as it would look with the clock of the DNP3 and IEC-104 files: timestamps cut to one second, order inside a second unknown (random).
    Same rows, same partitions. Tests whether a coarse clock alone removes the benefit of context."""
    d = load_cic(); t = (d.ts // 1_000_000) * 1_000_000; k = np.lexsort((np.random.RandomState(seed).rand(len(t)), t)); e = DS(); e.name = 'cic1s'; e.feats = d.feats; e.benign = d.benign; e.ts = t[k]
    for f in ('X', 'y', 'lv1', 'lv2', 'scenario', 'session', 'orig'): setattr(e, f, getattr(d, f)[k])
    return e

LOADERS = dict(cic=load_cic, cic1s=load_cic1s, dnp3=load_dnp3, dnp3pub=load_dnp3pub, iec=load_iec, cicbg=load_cicbg)

def load(name):
    return LOADERS[name]()

# ------------------------------------------------------------------ partitions
def _groups(key, ts):
    """Row indices of each group in time order (rows are already globally time ordered)."""
    out = {}
    for i, k in enumerate(key):
        out.setdefault(k, []).append(i)
    return {k: np.asarray(v) for k, v in out.items()}

def split_main(d, ratio=0.7):
    if d.orig is not None:
        return np.where(d.orig == 'train')[0], np.where(d.orig == 'test')[0]
    tr, te = [], []
    for k, idx in _groups(d.scenario, d.ts).items():
        n = int(round(len(idx) * ratio)); n = min(max(n, 1), len(idx) - 1)
        tr.append(idx[:n]); te.append(idx[n:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))

def split_ew(d, fold, K=5, key='scenario'):
    """Expanding window: blocks 0..K per group, fold k=1..K trains on blocks < k and tests on block k."""
    tr, te = [], []
    for k, idx in _groups(getattr(d, key), d.ts).items():
        n = len(idx); b = (np.arange(n) * (K + 1)) // n
        tr.append(idx[b < fold]); te.append(idx[b == fold])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))

def split_random(d, seed, ratio=0.7):
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(np.arange(len(d.y)), train_size=ratio, random_state=seed, stratify=d.y)
    return np.sort(tr), np.sort(te)

def inner_val(d, tr, frac=0.2, key='scenario'):
    """Last `frac` of every training scenario. Returns boolean mask over `tr`."""
    va = np.zeros(len(tr), bool)
    for k, idx in _groups(getattr(d, key)[tr], d.ts[tr]).items():
        n = len(idx)
        if n < 3: continue
        m = max(1, int(round(n * frac))); va[idx[n - m:]] = True
    return va

def get_split(d, protocol, fold, seed=0):
    if protocol == 'main': return split_main(d)
    if protocol == 'ew': return split_ew(d, fold, key='scenario')
    if protocol == 'ewx': return split_ew(d, fold, key='session')
    if protocol == 'random': return split_random(d, seed)
    if protocol == 'published': return np.where(d.published == 'train')[0], np.where(d.published == 'test')[0]
    raise ValueError(protocol)

# ------------------------------------------------------------------ levels
def problems(d):
    """Decision problems of the hierarchy. `rows` selects training rows, `target` is the label used."""
    P = []
    P.append(dict(name='FLAT', rows=np.ones(len(d.y), bool), target=d.y))
    P.append(dict(name='L1', rows=np.ones(len(d.y), bool), target=np.where(d.lv1 == 1, 'ATTACK', 'BENIGN').astype(object)))
    plats = sorted(set(d.lv2[d.lv1 == 1]))
    if len(plats) > 1:
        P.append(dict(name='L2', rows=d.lv1 == 1, target=d.lv2))
    for p in plats:
        P.append(dict(name='L3_' + p, rows=(d.lv1 == 1) & (d.lv2 == p), target=d.y))
    for q in P:
        q['classes'] = sorted(set(q['target'][q['rows']]))
    return P
