"""Published partitions of the DNP3 and IEC-104 balanced files: how are train and test related, and what do tree models reach on them?"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
R = paths.ROOT
F={'dnp3':(R+'DNP3_shield/data/CICFlowMeter_Training_Balanced.csv',R+'DNP3_shield/data/CICFlowMeter_Testing_Balanced.csv'),'iec':(R+'IEC104_shield/data/iec104_CICFLOWMETER_train_final.csv',R+'IEC104_shield/data/iec104_CICFLOWMETER_test_final.csv')}
for n,(a,b) in F.items():
    a=pd.read_csv(a);b=pd.read_csv(b);a['_o']=0;b['_o']=1;d=pd.concat([a,b],ignore_index=True);d.columns=[c.strip() for c in d.columns]
    d['t']=pd.to_datetime(d.Timestamp.astype(str),dayfirst=True); x=[c for c in d.columns if c not in ('Unnamed: 0','Unnamed: 0.1','Flow ID','Src IP','Src Port','Dst IP','Dst Port','Protocol','Timestamp','Label','_o','t')]
    X=d[x].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0).astype('float32').values; y=d.Label.values; o=d._o.values
    s=d.sort_values('t',kind='stable'); r=[]; 
    for c,g in s.groupby('Label'): q=g._o.values; r.append(np.mean(q[1:][q[1:]==1]==q[:-1][q[1:]==1]))
    print(n,'share of test flows whose predecessor in the class is also test: %.2f (0.30 if random)'%np.mean(r))
    print('  hosts: test flows whose source/destination pair occurs in train with same class: %.2f'%np.mean(pd.Series(list(zip(d['Src IP'],d['Dst IP'],y)))[o==1].isin(set(zip(d['Src IP'][o==0],d['Dst IP'][o==0],y[o==0])))))
    sd=X[o==0].std(0)+1e-9; sh=np.abs(X[o==1].mean(0)-X[o==0].mean(0))/sd; k=np.argsort(-sh)[:5]; print('  largest mean shift train->test (sd):',[(x[i],round(float(sh[i]),2)) for i in k])
    rd=lambda Z: pd.util.hash_pandas_object(pd.DataFrame(Z),index=False).values; h=rd(X); print('  exact copies of a training flow in test: %.3f'%np.isin(h[o==1],h[o==0]).mean())
    cl={c:i for i,c in enumerate(sorted(set(y)))}; Y=np.array([cl[v] for v in y]); ri=train_test_split(np.arange(len(y)),test_size=int((o==1).sum()),stratify=Y,random_state=0)
    for nm,(tr,te) in (('published',(np.where(o==0)[0],np.where(o==1)[0])),('random',ri)):
        z=[]
        for m in (RandomForestClassifier(600,n_jobs=12,random_state=0),ExtraTreesClassifier(600,n_jobs=12,random_state=0),XGBClassifier(n_estimators=400,max_depth=6,learning_rate=.05,n_jobs=12,tree_method='hist')):
            p=m.fit(X[tr],Y[tr]).predict(X[te]); z.append('%s acc %.2f f1 %.2f'%(type(m).__name__[:8],100*accuracy_score(Y[te],p),100*f1_score(Y[te],p,average='macro')))
        print('  %-9s (%d classes)'%(nm,len(cl)),' | '.join(z))
