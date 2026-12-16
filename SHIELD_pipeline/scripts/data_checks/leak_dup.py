"""How much of the test partition has a near-copy in training, under random and chronological splitting?"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import data, numpy as np, json
from sklearn.neighbors import NearestNeighbors
import context
out={}
for n in ['cic','dnp3','iec']:
    d=data.load(n)
    for proto in ['random','main']:
        r=[]
        for s in ([0,1,2,3,4] if proto=='random' else [0]):
            tr,te=data.get_split(d,proto,0,s); sc=context.LogScaler().fit(np.nan_to_num(d.X[tr])); A,B=sc.transform(np.nan_to_num(d.X[tr])),sc.transform(np.nan_to_num(d.X[te]))
            # exact copy of the feature vector in training
            S=set(map(bytes,np.ascontiguousarray(np.nan_to_num(d.X[tr])))); ex=np.mean([bytes(x) in S for x in np.ascontiguousarray(np.nan_to_num(d.X[te]))])
            dist,ix=NearestNeighbors(n_neighbors=1,n_jobs=24).fit(A).kneighbors(B); same=d.y[tr][ix[:,0]]==d.y[te]
            # temporal neighbour: closest training flow of the same class in time
            gap=np.full(len(te),np.inf)
            for c in set(d.y):
                a=np.sort(d.ts[tr][d.y[tr]==c]); m=np.where(d.y[te]==c)[0]; t=d.ts[te][m]; k=np.searchsorted(a,t)
                lo=np.where(k>0,t-a[np.clip(k-1,0,None)],np.inf); hi=np.where(k<len(a),a[np.clip(k,None,len(a)-1)]-t,np.inf); gap[m]=np.minimum(np.abs(lo),np.abs(hi))
            unit={'cic':1e4,'dnp3':1e6,'iec':1e6}[n]
            r.append([100*ex,100*(gap<=unit).mean(),np.median(dist),100*same.mean()])
        m=np.mean(r,0); out[n+'|'+proto]=m.tolist()
        print('%-5s %-7s exact feature copy in train %.1f%% | same-class train flow within %s %.1f%% | median NN distance %.3f | 1-NN accuracy %.1f%%'%(n,proto,m[0],{'cic':'10 ms','dnp3':'1 s','iec':'1 s'}[n],m[1],m[2],m[3]),flush=True)
json.dump(out,open(paths.RESULTS + 'data_checks/leak_dup.json','w'))
