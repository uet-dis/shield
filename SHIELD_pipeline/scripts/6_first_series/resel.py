"""S4 of the FIRST VERSION recomputed with the first version's own saved models (nothing is retrained).
Only change: the pool of every level = top-K by macro-F1 on the first version's own validation rows, one MI setting for both datasets,
no CatBoost factor. Rule fixed before any result was seen: K=5, MI weights of the CIC notebook (.45/.45/.1, T .3, lambda .85),
context score = validation macro-F1. K=3 and the hand-made pools are printed for information.
Reads the original folders, writes only results/first_series/resel.json."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import json, os, sys, re, joblib, numpy as np, scipy.stats, sklearn.ensemble, pandas, warnings, matplotlib
import torch
matplotlib.use('Agg'); warnings.filterwarnings('ignore')
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, recall_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
ROOT=paths.ROOT
def cells(p): return [''.join(c['source']) for c in json.load(open(p))['cells']]
def nb(p, ids, sub=()):
    g={'__name__':'nb'}; C=cells(p)
    for i in ids:
        s=C[i]
        for a,b in sub: s=s.replace(a,b)
        s=re.sub(r'(?m)^(\s*)(os\.makedirs\(.*|MATRIX_DIR\.mkdir.*)$',r'\1pass',s)
        if isinstance(ids,dict) and ids[i]: s=s[:s.index(ids[i])]
        exec(s,g)
    return g
def fpr(y,p):
    L=sorted(set(y)|set(p)); c=confusion_matrix(y,p,labels=L); return 100*np.mean([(c[:,i].sum()-c[i,i])/(c.sum()-c[i].sum()) for i in range(len(L))])
def met(y,p,ben): return dict(acc=100*accuracy_score(y,p),f1=100*f1_score(y,p,average='macro',zero_division=0),dr=100*recall_score(y,p,average='macro',zero_division=0),far=fpr(y,p),bfar=100*np.mean(p[y==ben]!=ben))
def dl(g,name,d,c):
    k={'MLP':'MLPClassifier','TabNet':'TabNetClassifier','FTT':'FTTransformerClassifier'}[name]; return g[k](d,c)
class M:
    def __init__(s,name,model,le,sc=None): s.name,s.m,s.le,s.sc=name,model,le,sc
    def p(s,X):
        if s.sc is not None:
            s.m.eval(); out=[]
            with torch.no_grad():
                Z=torch.tensor(s.sc.transform(X),dtype=torch.float32)
                for i in range(0,len(Z),512): out.append(torch.softmax(s.m(Z[i:i+512].cuda()),1).cpu().numpy())
            return np.concatenate(out)
        P=np.asarray(s.m.predict_proba(X)); mc=[str(c) for c in np.ravel(s.m.classes_)]; ex=[str(c) for c in s.le.classes_]
        if mc!=ex: ex=[str(i) for i in range(len(ex))]
        return P[:,[mc.index(c) for c in ex]]
def load(g,d,pre,le,dim,scaler_fn,tag=''):
    r=[]
    for n in ['ET','RF','XGB','CatBoost','LightGBM']:
        f='%s%s.pkl'%(d+pre,n)
        if os.path.exists(f): r.append(M(tag+n,joblib.load(f),le))
    for n in ['MLP','TabNet','FTT']:
        f='%s%s.pt'%(d+pre,n)
        if os.path.exists(f):
            net=dl(g,n,dim,len(le.classes_)); ck=torch.load(f,map_location='cpu',weights_only=False); net.load_state_dict(ck['state_dict']); net.cuda()
            sf=f.replace('.pt','_scaler.pkl'); r.append(M(tag+n,net,le,joblib.load(sf) if os.path.exists(sf) else (ck.get('scaler') or scaler_fn())))
    return r
class L:
    """one level: probabilities of all models on validation and test rows"""
    def __init__(s,models,Xv,yv,Xt,idx=None):
        s.le=models[0].le; s.names=[m.name for m in models]; s.V=np.stack([m.p(Xv[m.view] if hasattr(m,'view') else Xv) for m in models],1); s.T=np.stack([m.p(Xt[m.view] if hasattr(m,'view') else Xt) for m in models],1)
        s.val=np.array([f1_score(yv,s.le.classes_[s.V[:,k].argmax(1)],average='macro') for k in range(len(models))])
    def pool(s,K,allow=None):
        o=[k for k in np.argsort(-s.val,kind='stable') if allow is None or allow(s.names[k])]; return o[:K]
def fuse(P,how,mi,ctx):
    if how=='SV': return P.mean(1)
    if how=='HV':
        a=P.argmax(2); return np.stack([(a==c).sum(1) for c in range(P.shape[2])],1).astype(float)
    class D:
        def __init__(s,i): s.i=i; s.name=''
        def predict_proba(s,X): return P[:,s.i]
    return mi([D(i) for i in range(P.shape[1])],P[:,0],.45,.45,.1,context_scores=ctx)[0]
def show(tag,r,res): res[tag]=r; print('%-34s'%tag,' '.join('%s %6.2f'%(k,v) for k,v in r.items()),flush=True)
res={}; KS=(5,3)
# ---------- CIC
os.chdir(ROOT+'CICModbus2023_shield/code'); g=nb('6_SHIELD.ipynb',[1,3,5,6,8,9,11,13,19]); mi=g['mi_ensemble']; Xa,Xt=g['X_tr_full'],g['X_te_full']
d=str(g['MODEL_DIR'])+'/'; tr,va=np.array(g['train_idx']),np.array(g['val_idx']); y1,y2,y=g['y_lv1_train'],g['y_lv2_train'],g['y_label_train']; yt=g['y_label_test']; dim=Xa.shape[1]
at=tr[y1[tr]=='ATTACKS']; av=va[y1[va]=='ATTACKS']; S=lambda i: (lambda: StandardScaler().fit(Xa[i]))
lv={'L1':L(load(g,d,'L1_model_',g['le_l1'],dim,S(tr)),Xa[va],y1[va],Xt),'L2':L(load(g,d,'L2_model_',g['le_l2'],dim,S(at)),Xa[av],y2[av],Xt)}
for p in ['EXTERNAL','SCADA','IED']:
    r=np.where(y2==p)[0]; a,b=[],[]
    for c in np.unique(y[r]):
        i=r[y[r]==c]; sp=max(1,int(len(i)*.8)); sp=len(i)-1 if len(i)-sp<1 else sp; a+=list(i[:sp]); b+=list(i[sp:])
    lv[p]=L(load(g,d,'L3_%s_model_'%p,g['le_l3'][p],dim,S(np.array(a))),Xa[b],y[b],Xt)
def cic(pools,how):
    q={k:fuse(lv[k].T[:,pools[k]],how,mi,lv[k].val[pools[k]]).argmax(1) for k in lv}; out=np.full(len(yt),'BENIGN',object); a=lv['L1'].le.classes_[q['L1']]=='ATTACKS'; pl=lv['L2'].le.classes_[q['L2']]
    for p in ['EXTERNAL','SCADA','IED']: m=a&(pl==p); out[m]=lv[p].le.classes_[q[p]][m]
    return out
ben='BENIGN'; hand={'L1':['RF'],'L2':['RF','TabNet'],'EXTERNAL':['XGB','CatBoost'],'SCADA':['CatBoost','FTT'],'IED':['RF','CatBoost']}
for k in lv: print(k,{n:round(100*v,1) for n,v in zip(lv[k].names,lv[k].val)})
for how in ['HV','SV','MI']: show('cic hand-made pool '+how,met(yt,cic({k:[lv[k].names.index(n) for n in hand[k]] for k in lv},how),ben),res)
for K in (1,)+KS:
    P={k:lv[k].pool(K) for k in lv}; print('   pools',K,{k:[lv[k].names[i] for i in P[k]] for k in P})
    for how in (['SV'] if K==1 else ['HV','SV','MI']): show('cic val top-%d %s'%(K,how),met(yt,cic(P,how),ben),res)
# ---------- DNP3
os.chdir(ROOT+'DNP3_shield/code'); RP=[]; sub=RP+[("DATA_DIR = ","DATA_DIR = '%sDNP3_shield' #"%ROOT)]
h=nb('7_gmi_trident_load.ipynb',[1,3],sub); C=cells('6_trident_lite.ipynb')
import builtins
t=nb('6_trident_lite.ipynb',{1:None,3:None,4:None,5:'train_dataset = SegmentDataset',6:None},[])
ck=torch.load(ROOT+'DNP3_shield/models/TRIDENT/gru_encoder_final.pt',map_location='cuda',weights_only=False); nl=sum(k.startswith('gru.weight_ih') for k in ck['state_dict']); hd=ck['state_dict']['gru.weight_hh_l0'].shape[1]; print('gru ckpt',nl,hd,ck.get('config')); net=t['GRUEncoder'](t['n_feat'],hd,nl,.1).cuda(); net.load_state_dict(ck['state_dict']); net.eval()
def emb(X,gid):
    E=np.zeros((len(X),hd),np.float32); Z,_=t['transform_features'](X,ck['scaler'])
    with torch.no_grad():
        for k in np.unique(gid): i=np.where(gid==k)[0]; E[i]=net.get_embedding(torch.tensor(Z[i]).unsqueeze(0).cuda()).squeeze(0).cpu().numpy()
    return E
Bt,Be=t['X_base_full'],t['X_base_test']; TE=[np.concatenate([Bt,t['temp_train'],emb(Bt,t['group_ids'])],1).astype(np.float32),np.concatenate([Be,t['temp_test'],emb(Be,t['group_ids_test'])],1).astype(np.float32)]
assert len(Bt)==len(h['X_full']); same=(h['y_label_train']==t['train_df']['Label'].values).all() and (h['y_label_test']==t['test_df']['Label'].values).all(); print('same row order',same)
y1,y,yt=h['y_lv1_train'],h['y_label_train'],h['y_label_test']; tr,va=np.array(h['train_idx']),np.array(h['val_idx'])
# validation rows: last 20% of every class (the first notebook of S1/S2 used this rule; the fusion notebook split by benign/attack only)
tr,va=[],[]
for c in np.unique(y): i=np.where(y==c)[0]; sp=int(round(len(i)*.8)); tr+=list(i[:sp]); va+=list(i[sp:])
tr,va=np.array(sorted(tr)),np.array(sorted(va)); at,av=tr[y1[tr]=='ATTACK'],va[y1[va]=='ATTACK']
Xv={'S':h['X_full'],'TE':TE[0]}; XT={'S':h['X_test'],'TE':TE[1]}; lv={}
for k,pre,le,vr,yy in [('L1','l1_',h['le_l1'],va,y1),('L3','specialist_',h['le_spec'],av,y)]:
    ms=[]
    for v,dd in [('S','router_specialist_lv1_label'),('TE','TRIDENT')]:
        for m in load(t,ROOT+'DNP3_shield/models/%s/'%dd,pre,le,Xv[v].shape[1],None,v+'/'): m.view=v; ms.append(m)
    lv[k]=L(ms,{v:Xv[v][vr] for v in Xv},yy[vr],XT); print(k,{n:round(100*v,1) for n,v in zip(lv[k].names,lv[k].val)})
def dnp(P,how):
    a=lv['L1'].le.classes_[fuse(lv['L1'].T[:,P['L1']],how,mi,lv['L1'].val[P['L1']]).argmax(1)]; b=lv['L3'].le.classes_[fuse(lv['L3'].T[:,P['L3']],how,mi,lv['L3'].val[P['L3']]).argmax(1)].astype(object)
    return np.where(a=='ATTACK',b,'NORMAL')
hand={'L1':['S/CatBoost','S/XGB'],'L3':['S/CatBoost','S/RF','S/MLP']}
for how in ['HV','SV','MI']: show('dnp3 hand-made pool '+how,met(yt,dnp({k:[lv[k].names.index(n) for n in hand[k]] for k in lv},how),'NORMAL'),res)
for nm,al in [('S',lambda n:n[:2]=='S/'),('TE',lambda n:n[:2]=='TE'),('S+TE',None)]:
    for K in (1,)+KS:
        P={k:lv[k].pool(K,al) for k in lv}; print('   pools',nm,K,{k:[lv[k].names[i] for i in P[k]] for k in P})
        for how in (['SV'] if K==1 else ['HV','SV','MI']): show('dnp3 %s val top-%d %s'%(nm,K,how),met(yt,dnp(P,how),'NORMAL'),res)
json.dump(res,open(paths.RESULTS+'first_series/resel.json','w'),indent=1)
