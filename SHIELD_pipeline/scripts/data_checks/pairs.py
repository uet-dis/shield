"""Are the hosts of a flow a proxy of its label? (basis of one sentence in the discussion: why a history per host pair is not evaluated).
Prints, per dataset, the number of host pairs, how many pairs carry one attack type only, and the accuracy of a majority label per pair (train -> test)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import pandas as pd, numpy as np, sys
R = paths.ROOT
def pair(a, b): a = a.astype(str).values; b = b.astype(str).values; return np.where(a < b, a + "~" + b, b + "~" + a)
def show(n, p, y, ben):
    d = pd.DataFrame(dict(p=p, y=np.asarray(y).astype(str))); g = d.groupby("p")["y"]; a = d[d.y != ben]; ga = a.groupby("p")["y"]
    maj = g.agg(lambda s: s.value_counts().index[0]); print("%s: %d flows, %d pairs | attack flows %d on %d pairs | attack types per pair: mean %.2f, max %d | pairs with benign and attack: %d | majority label per pair: accuracy %.1f %%" % (
        n, len(d), g.ngroups, len(a), ga.ngroups, ga.nunique().mean(), ga.nunique().max(), int(sum(1 for q, s in g if s.eq(ben).any() and s.ne(ben).any())), 100 * (d.p.map(maj) == d.y).mean()))
    t = a.groupby("p").agg(n=("y", "size"), types=("y", "nunique"), ex=("y", lambda s: ",".join(s.value_counts().index[:4]))).sort_values("n", ascending=False).head(8); print(t.to_string())
import glob
d = pd.concat([pd.read_csv(R + "DNP3_shield/data/CICFlowMeter_Training_Balanced.csv"), pd.read_csv(R + "DNP3_shield/data/CICFlowMeter_Testing_Balanced.csv")]); d.columns = [c.strip() for c in d.columns]
s = [c for c in d.columns if c.lower().replace("_", " ") in ("src ip", "source ip")][0]; t = [c for c in d.columns if c.lower().replace("_", " ") in ("dst ip", "destination ip")][0]; show("DNP3", pair(d[s], d[t]), d["Label"], "NORMAL")
i = pd.concat([pd.read_csv(R + "IEC104_shield/data/iec104_CICFLOWMETER_train_final.csv"), pd.read_csv(R + "IEC104_shield/data/iec104_CICFLOWMETER_test_final.csv")]); show("IEC-104", pair(i["Src IP"], i["Dst IP"]), i["Label"], "NORMAL")
