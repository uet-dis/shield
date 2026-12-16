"""DNP3 main split, seed 42: which benign test flows do the models flag, when were they recorded, and which training flows are nearest to them?
Reads stored predictions. Writes results/data_checks/benign_dnp3.json."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import json, collections, numpy as np, pandas as pd, data
from context import LogScaler
d = data.load('dnp3'); z = np.load(paths.RESULTS + 'predictions/dnp3_main_f0_s42.npz'); te = z['te']; cls = z['classes']; y = cls[z['y']]; b = np.where(y == d.benign)[0]
M = ['flat@S@' + m for m in ('ET', 'RF', 'XGB', 'CatBoost', 'LightGBM', 'MLP', 'TabNet', 'FTT')] + ['seq@' + m for m in ('LSTM', 'CNNLSTM', 'FlowTrans', 'CNNTrans')] + ['hierMI@S', 'hierMI@S+TE+Q']  # models of the main table
F = np.stack([cls[z[m]][b] != d.benign for m in M]); hit = F.sum(0) > len(M) / 2           # benign test flows flagged by most models
t = pd.to_datetime(d.ts[te][b], unit='us'); may18 = np.asarray(t.strftime('%Y-%m-%d') == '2020-05-18'); tr, _ = data.split_main(d); X = np.nan_to_num(d.X); s = LogScaler().fit(X[tr]); B = s.transform(X[tr])
D = lambda A: ((A[:, None] - B[None]) ** 2).sum(2)
nn_hit = D(s.transform(X[te][b][hit])).argsort(1)[:, :5]; nn_oth = D(s.transform(X[te][b][~hit])).argsort(1)[:, :5]
out = {'benign_test_flows': int(len(b)), 'flagged_by_most_models': int(hit.sum()), 'positions': [int(i) for i in np.where(hit)[0]],
       'flagged_by_most_models_per_day': dict(collections.Counter(t[hit].strftime('%Y-%m-%d'))), 'time_range_on_2020-05-18': [str(t[hit & may18].min()), str(t[hit & may18].max())],
       'flagged_per_model': {m: {'flagged': int(f.sum()), 'share_of_benign': float(100 * f.mean()), 'on_2020-05-18': int((f & may18).sum()), 'share_on_2020-05-18': float(100 * (f & may18).sum() / max(f.sum(), 1))} for m, f in zip(M, F)},
       'block_predicted_as_by_static_pool': dict(collections.Counter(cls[z['hierMI@S']][b][hit].tolist())),
       'block_5_nearest_training_labels': dict(collections.Counter(d.y[tr][nn_hit].ravel().tolist())),
       'other_benign_5_nearest_training_labels': dict(collections.Counter(d.y[tr][nn_oth].ravel().tolist()))}
json.dump(out, open(paths.RESULTS + 'data_checks/benign_dnp3.json', 'w'), indent=1)
