"""First series for IEC-104: the notebooks of the first series (CIC-Modbus-2023 pipeline, notebooks 2-6) run on IEC-104 (Tables 3 and 4). Rules fixed before the runs: segmentation and gap features of the DNP3 notebook (1 s clock), GRU, models and hierarchy of the CIC notebooks; seed 42; trees on the CPU.
usage: python first_iec.py prep|kfold|base|hier|ctx"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import sys, os, json, re
import numpy as np, sklearn.ensemble, pandas as pd, warnings, matplotlib
matplotlib.use('Agg'); warnings.filterwarnings('ignore')
ROOT=paths.ROOT; CIC=ROOT+'CICModbus2023_shield/code/'; DNP=ROOT+'DNP3_shield/code/'
DATA=ROOT+'IEC104_shield/data/first_series/'; OUT=paths.RESULTS+'first_series/iec/'; W=paths.CACHE+'first_series_iec/'   # W: working folder (code, models, matrix; data -> DATA)
for x in ('code','models','matrix'): os.makedirs(W+x,exist_ok=True)
os.makedirs(DATA,exist_ok=True); os.makedirs(OUT,exist_ok=True)
if not os.path.lexists(W+'data'): os.symlink(os.path.abspath(DATA),W+'data')
part=sys.argv[1]
SUB=[('is_binary=False\n','is_binary=True\n'),("sort_values('Timestamp')","sort_values('Timestamp',kind='stable')"),('sort_values("Timestamp")','sort_values("Timestamp",kind="stable")'),
 ('"gpu_hist"','"hist"'),("'gpu_hist'","'hist'"),(', gpu_id=0',''),('gpu_id=0,',''),('task_type="GPU", devices="0"','thread_count=24'),("task_type='GPU', devices='0'",'thread_count=24'),('task_type="GPU"','thread_count=24'),('n_jobs=-1','n_jobs=24'),
 ('["EXTERNAL", "IED", "SCADA"]','["COMMAND", "FLOOD"]'),("['EXTERNAL', 'IED', 'SCADA']","['COMMAND', 'FLOOD']"),("['EXTERNAL', 'SCADA', 'IED']","['COMMAND', 'FLOOD']"),('plt.show()','pass')]
def cells(p): return [''.join(c['source']) for c in json.load(open(p))['cells']]
def run(g,p,ids,extra=()):
    C=cells(p)
    for i in ids:
        s=C[i]
        for a,b in SUB+list(extra): s=s.replace(a,b)
        assert 'gpu' not in s.lower() or i in (1,),(p,i,[l for l in s.split('\n') if 'gpu' in l.lower()])
        exec(compile(s,os.path.basename(p)+'#%d'%i,'exec'),g)
    return g
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, recall_score
def fpr(y,p):
    L=sorted(set(y)|set(p)); c=confusion_matrix(y,p,labels=L); return 100*np.mean([(c[:,i].sum()-c[i,i])/(c.sum()-c[i].sum()) for i in range(len(L))])
def met(y,p): y=np.asarray(y); p=np.asarray(p); return dict(acc=100*accuracy_score(y,p),f1=100*f1_score(y,p,average='macro',zero_division=0),dr=100*recall_score(y,p,average='macro',zero_division=0),far=fpr(y,p))
def out(n,o):
    json.dump(o,open(OUT+'res_%s.json'%n,'w'),indent=1)
    for k,v in o.items(): print('RES',k,v,flush=True)
if part=='prep':
    import data
    d=data.load('iec'); tr,te=data.split_main(d)
    for n,i in (('train',tr),('test',te)):
        f=pd.DataFrame(d.X[i],columns=d.feats); f['Timestamp']=pd.to_datetime(d.ts[i],unit='us'); b=d.lv1[i]==0
        f['Label']=np.where(b,'BENIGN',d.y[i]); f['Label_lv1']=np.where(b,'BENIGN','ATTACKS'); f['Label_lv2']=np.where(b,'BENIGN',d.lv2[i]); f.to_csv(DATA+'%s_final_cleaned.csv'%n,index=False); print(n,f.shape,f.Label.value_counts().to_dict())
    sys.exit()
import torch; torch.set_num_threads(24)
os.chdir(W+'code'); g={'__name__':'nb','display':print}
if part=='kfold':
    run(g,CIC+'2_kfold_baseline.ipynb',[1,2,3,4])
    out(part,{n:{a:100*float(np.mean([f[b] for f in r])) for a,b in (('acc','acc'),('f1','f1_macro'),('dr','recall'),('far','fpr'))} for n,r in g['fold_results'].items()})
    np.savez(OUT+'pred_kfold.npz',y=g['y_all'],classes=np.array(g['classes'],str),**g['all_preds'])
if part=='base':
    P={}
    run(g,CIC+'3_baseline_with_correct_time_order.ipynb',[1,3,5]); e0=g['eval_and_save']
    def e(name,model,Xv,yv,Xt,yt,*a,predict_fn=None,**k):
        q=np.ravel((predict_fn or model.predict)(Xt)).astype(int); P[name]=q; v=np.ravel((predict_fn or model.predict)(Xv)).astype(int); m=met(yt,q); m['val_f1']=100*f1_score(yv,v,average='macro'); print('RES',name,m,flush=True); return dict(model=name,**m)
    g['eval_and_save']=e; run(g,CIC+'3_baseline_with_correct_time_order.ipynb',[7,9,10]); out(part,{r['model']:{k:v for k,v in r.items() if k!='model'} for r in g['all_results']}); np.savez(OUT+'pred_base.npz',y=g['y_test'],classes=np.array(g['classes'],str),**P)
if part=='hier':
    run(g,CIC+'4_hierarchical.ipynb',[1,3,4]); g['plot_cm']=lambda *a,**k:None; run(g,CIC+'4_hierarchical.ipynb',[6,8,10],[('"EXTERNAL": sorted(set(y_label_train[y_lv2_train == "EXTERNAL"])),','"COMMAND": sorted(set(y_label_train[y_lv2_train == "COMMAND"])),'),('"SCADA": sorted(set(y_label_train[y_lv2_train == "SCADA"])),','"FLOOD": sorted(set(y_label_train[y_lv2_train == "FLOOD"])),'),('"IED": sorted(set(y_label_train[y_lv2_train == "IED"])),','')])
    o=met(g['y_label_test'],g['final_pred']); o['models']=[g['lv1_best_name'],g['lv2_best_name']]+[r['best_model'] for r in g['specialist_results'].values()]; out(part,{'S2':o})
if part=='ctx':
    N5=CIC+'5_context-aware_hierarchical.ipynb'; run(g,N5,[1,3]); run(g,DNP+'6_trident_lite.ipynb',[4]); run(g,N5,[10,12,14]); g['plot_cm']=lambda *a,**k:None
    # keep every trained model with its probabilities on validation and test rows of the level
    keep={}; run(g,N5,[16]); res={'S3':met(g['y_label_test'],g['final_pred'])}; res['S3']['models']=[g['l1_best_name'],g['l2_best_name']]+[g['specialists'][p]['name'] for p in g['specialists']]
    run_mi={}; run(run_mi,CIC+'6_SHIELD.ipynb',[1,19]); mi=run_mi['mi_ensemble']
    import joblib
    Xa,Xt,y1,y2,y,yt=g['X_tr_full'],g['X_te_full'],g['y_lv1_train'],g['y_lv2_train'],g['y_label_train'],g['y_label_test']; tr,va=np.array(g['train_idx']),np.array(g['val_idx']); av=va[y1[va]=='ATTACKS']
    from sklearn.preprocessing import LabelEncoder
    def sp(p):
        r=np.where(y2==p)[0]; b=[]
        for c in np.unique(y[r]): i=r[y[r]==c]; b+=list(i[max(1,int(len(i)*.8)):])
        return np.array(b)
    def level(pre,rows,yy,view,d):
        le=LabelEncoder().fit(yy[rows]); V,T,n,val=[],[],[],[]; A,B=(Xa,Xt) if view=='TE' else (g['X_full'],g['X_test'])
        for m in ['ET','RF','XGB','CatBoost','LightGBM','MLP','TabNet','FTT']:
            if m in ('MLP','TabNet','FTT'):
                net=g[{'MLP':'MLPClassifier','TabNet':'TabNetClassifier','FTT':'FTTransformerClassifier'}[m]](A.shape[1],len(le.classes_)); ck=torch.load(d+pre+m+'.pt',map_location='cpu',weights_only=False); net.load_state_dict(ck['state_dict']); net.eval()
                def pr(X):
                    with torch.no_grad(): return torch.softmax(net(torch.tensor(ck['scaler'].transform(X),dtype=torch.float32)),1).numpy()
            else:
                mod=joblib.load(d+pre+m+'.pkl'); assert [int(c) for c in np.ravel(mod.classes_)]==list(range(len(le.classes_))); pr=lambda X: np.asarray(mod.predict_proba(X))
            V.append(pr(A[rows])); T.append(pr(B)); n.append(m); val.append(f1_score(yy[rows],le.classes_[V[-1].argmax(1)],average='macro'))
        return dict(c=le.classes_,T=np.stack(T,1),n=n,val=np.array(val))
    def fuse(P,how,ctx):
        if how=='SV': return P.mean(1)
        if how=='HV': a=P.argmax(2); return np.stack([(a==c).sum(1) for c in range(P.shape[2])],1).astype(float)
        class D:
            def __init__(s,i): s.i=i
            def predict_proba(s,X): return P[:,s.i]
        return mi([D(i) for i in range(P.shape[1])],P[:,0],.45,.45,.1,context_scores=ctx)[0]
    for view,d,u in (('TE',W+'models/context_hierarchical/','L3_%s_model_'),('S',W+'models/hierarchical/','L3_%s_model_')):
        if view=='S':
            import time
            while not os.path.exists(OUT+'res_hier.json'): time.sleep(20)
        lv={'L1':level('L1_model_',va,y1,view,d),'L2':level('L2_model_',av,y2,view,d)}; lv.update({p:level(u%p,sp(p),y,view,d) for p in ('COMMAND','FLOOD')})
        for K in (5,1):
            pool={k:np.argsort(-lv[k]['val'],kind='stable')[:K] for k in lv}
            for how in (('HV','SV','MI') if K>1 else ('SV',)):
                q={k:lv[k]['c'][fuse(lv[k]['T'][:,pool[k]],how,lv[k]['val'][pool[k]]).argmax(1)] for k in lv}; f=np.full(len(yt),'BENIGN',object)
                for p in ('COMMAND','FLOOD'): m=(q['L1']=='ATTACKS')&(q['L2']==p); f[m]=q[p][m]
                o=met(yt,f); o['bfar']=100*float(np.mean(f[yt=='BENIGN']!='BENIGN'))
                if how=='SV': o['pool']={k:[lv[k]['n'][i] for i in pool[k]] for k in lv}; o['val']={k:dict(zip(lv[k]['n'],(100*lv[k]['val']).round(1).tolist())) for k in lv}
                res['%s top%d %s'%(view,K,how)]=o
    out(part,res)
