"""Attack-day background of CIC-Modbus-2023. The dataset leaves these flows unlabelled ("NeedManualLabel").
A flow is benign by topology when neither endpoint is the attacking node of that day."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import pandas as pd, numpy as np, re, data, sys
# usage: extract_bg.py <unlabelled CIC-Modbus-2023 flow file (unlabel_lv.csv, made by CICModbus2023_shield/labeling)>
P = sys.argv[1] if len(sys.argv) > 1 else data.ROOT + 'CICModbus2023_shield/data/unlabel_lv.csv'; OUT = paths.CACHE + 'cic_background.pkl'; os.makedirs(os.path.dirname(OUT), exist_ok=True)
d = data.load('cic'); tr, te = data.split_main(d)
attacker = lambda day: '185.175.0.7' if day < '2023-03-01' else ('185.175.0.3' if day <= '2023-03-22' else '185.175.0.5')
# time windows of the attack flows of the MAIN test partition (one window per scenario, padded by 60 s)
W = []
for s in sorted(set(d.scenario[te])):
    if 'BENIGN' in s: continue
    t = d.ts[te][d.scenario[te] == s]; W.append((s, t.min() - 60_000_000, t.max() + 60_000_000))
W.sort(key=lambda w: w[1]); print(len(W), 'attack windows, hours', round(sum(b - a for _, a, b in W) / 3.6e9, 1), flush=True)
ren = lambda c: re.sub(r'[ /]', '_', c.strip()); keep = []; cnt = {}
for i, c in enumerate(pd.read_csv(P, chunksize=500_000, low_memory=False)):
    ts = pd.to_datetime(c['Timestamp']).values.astype('datetime64[us]').astype('int64'); day = c['Timestamp'].str[:10].values
    att = np.array([attacker(x) for x in day]); inv = (c['Src IP'].values == att) | (c['Dst IP'].values == att); lab = c['Label'].values
    for k, n in pd.Series(list(zip(day, lab, c['Label_lv2'].values, inv))).value_counts().items(): cnt[k] = cnt.get(k, 0) + int(n)
    inwin = np.zeros(len(c), bool)
    for _, a, b in W: inwin |= (ts >= a) & (ts <= b)
    m = (lab == 'NeedManualLabel') & ~inv
    rnd = np.random.RandomState(i).rand(len(c)) < 0.02                       # a 2 % sample of everything else, for a marginal estimate
    k = m & (inwin | rnd); q = c[k].copy(); q['_ts'] = ts[k]; q['_win'] = inwin[k]; q.columns = [x if x.startswith('_') else ren(x) for x in q.columns]; keep.append(q)
    print(i, len(c), int(k.sum()), int((m & inwin).sum()), flush=True)
b = pd.concat(keep, ignore_index=True).sort_values('_ts', kind='stable').reset_index(drop=True); b.to_pickle(OUT)
print('saved', len(b), 'in windows', int(b['_win'].sum())); print(pd.Series(cnt).sort_index().to_string())
miss = [f for f in d.feats if f not in b.columns]; print('missing features', miss)
