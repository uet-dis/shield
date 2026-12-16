"""DNP3 published partition: what do the two row-index columns and the port numbers add to ExtraTrees? Writes results/data_checks/pub_index.json."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import json, numpy as np, pandas as pd, data, anal
from sklearn.ensemble import ExtraTreesClassifier
NJ = int(os.environ.get('SHIELD_NJ', 12))
d = data.load('dnp3pub'); tr, te = data.get_split(d, 'published', 0)
p = paths.ROOT + 'DNP3_shield/data/'; df = pd.concat([pd.read_csv(p + 'CICFlowMeter_Training_Balanced.csv'), pd.read_csv(p + 'CICFlowMeter_Testing_Balanced.csv')], ignore_index=True); df.columns = [c.strip() for c in df.columns]
t = pd.to_datetime(df['Timestamp'].astype(str), format='%d/%m/%Y %I:%M:%S %p').values.astype('datetime64[us]').astype('int64'); df = df.iloc[np.argsort(t, kind='stable')].reset_index(drop=True)
assert (df['Label'].values == d.y).all()                       # same row order as the data adapter
ix = [c for c in df.columns if c.startswith('Unnamed')]; po = ['Src Port', 'Dst Port', 'Protocol']
out = {'numeric_columns': int(sum(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns)), 'flow_features': len(d.feats), 'index_columns': ix, 'port_columns': po, 'n_train': int(len(tr)), 'n_test': int(len(te))}
X = np.nan_to_num(d.X, nan=0.0)
for seed in (42, 43, 44):
    for nm, extra in (('flow', []), ('+index', ix), ('+ports', po), ('+both', ix + po)):
        Z = X if not extra else np.hstack([X, df[extra].values.astype('float32')])
        q = ExtraTreesClassifier(600, class_weight='balanced', n_jobs=NJ, random_state=seed).fit(Z[tr], d.y[tr]).predict(Z[te])
        s = anal.metrics(d.y[te], q, d.benign); out['ET|%s|%d' % (nm, seed)] = {'acc': float(s['acc']), 'f1': float(s['f1'])}
        print(seed, '%-7s acc %.2f f1 %.2f' % (nm, s['acc'], s['f1']))
os.makedirs(paths.RESULTS + 'data_checks', exist_ok=True); json.dump(out, open(paths.RESULTS + 'data_checks/pub_index.json', 'w'), indent=1)
