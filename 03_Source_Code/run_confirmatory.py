"""Fresh locked 17-source benchmark; never overwrites supplied historical logs.

The legacy baseline uses the supplied implementation; notebook-update RLBMLFS
uses the published update equations, float32, train min-max and fixed seed.
"""
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[v]='1'
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from evaluation.datasets import load_mulan_arff
from evaluation.metrics import evaluate_subset,evaluate_subset_ridge,compute_metrics
from algorithms.rodemlfs_exact import fit
from algorithms.rodemlfs import rodemlfs_fit
from baselines.baselines import select_mdfs,select_rfs_l21,select_rlbmlfs
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'09_Datasets/data'
NAMES=['flags','foodtruck','emotions','chd-49','water-quality','birds','genbase','yeast','scene','image','cal500','enron','health','gpositive-pse-aac','langlog','medical','slashdot']
METHODS=['Exact-MM','Legacy-RoDeMLFS','RLBMLFS-notebook','RLBMLFS-adapt','MDFS-adapt','L21-RFS-adapt','Variance']
RATIOS=[.1,.2,.3,.4,.5]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name, uncapped=False):
 if name=='health':
  f=DATA/'Health.mat';a=loadmat(f);X=np.vstack([a[k][0][0].T for k in ['train','test']]).astype(float);Y=(np.vstack([a[k][0][1].T for k in ['train','test']])>0).astype(float);hashes={f.name:sha(f)}
 else:
  a,b=DATA/(name+'.arff'),DATA/(name+'.xml')
  X,Y,_=load_mulan_arff(a,b,raw=True);hashes={a.name:sha(a),b.name:sha(b)}
 cap=len(X) if uncapped else 800 if name in ('langlog','medical','slashdot') else 2000 if name=='health' else len(X)
 ids=np.arange(len(X)) if len(X)<=cap else np.sort(np.random.default_rng(42).choice(len(X),cap,replace=False))
 return X[ids],Y[ids],ids,hashes

def prep(X,Y,tr,te,name,cap=400):
 x=X[tr].copy();z=X[te].copy()
 med=np.nanmedian(x,axis=0);med=np.nan_to_num(med,nan=0.);x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med)
 std=x.std(0);idx=np.flatnonzero(std>1e-12)
 # Deterministic cap for all high-dimensional sources, fitted only on train.
 if cap is not None and len(idx)>cap:idx=idx[np.argsort(-std[idx],kind='stable')[:cap]]
 x,z=x[:,idx],z[:,idx];mu=x.mean(0);sd=x.std(0)
 return (x-mu)/sd,(z-mu)/sd,Y[tr],Y[te],idx,sd

def rlb_update(X,Y):
 X=X.astype(np.float32);Y=Y.astype(np.float32);X=X-X.min(0);X/=np.maximum(X.max(0),np.finfo(np.float32).eps)
 eps=np.finfo(np.float32).eps
 C=(Y/np.maximum(np.linalg.norm(Y,axis=0),eps)).T@(Y/np.maximum(np.linalg.norm(Y,axis=0),eps))
 W=np.random.default_rng(0).random((X.shape[1],Y.shape[1]),dtype=np.float32)
 for _ in range(70):
  E=np.abs(Y-X@W);Z=1/np.maximum(E*(1+E),eps);r=np.linalg.norm(W,axis=1);D=1/np.maximum(r*(1+r),eps)
  A=C.sum(1)
  W=W*( (X.T@(Z*Y)+.7*(W@C)+.7*W) /np.maximum(X.T@(Z*(X@W))+.7*W*A+.7*((1/np.maximum(1+W@W.T,eps))@W)+2.5*D[:,None]*W,eps))
  At=W.T@W;C=C*(.35*At/np.maximum(.35*np.diag(At)[None,:],eps))
  if not np.isfinite(W).all():raise ArithmeticError("Nonfinite published update")
 return np.argsort(-np.linalg.norm(W,axis=1),kind='stable')
def logreg(x,y,z,yt,sel):
 a=x[:,sel];b=z[:,sel];p=np.empty((len(z),y.shape[1]))
 for j in range(y.shape[1]):
  if len(np.unique(y[:,j]))<2:p[:,j]=y[0,j]
  else:p[:,j]=LogisticRegression(C=1.,max_iter=500,solver='lbfgs').fit(a,y[:,j]).predict_proba(b)[:,1]
 return compute_metrics(yt,p)
def rank(method,x,y,sd):
 if method=='Exact-MM':
  rk,_,diag=fit(x,y,return_history=True)
  return rk,{'history':diag['history'],'residuals':diag['linear_residuals'],'rounding_rejections':diag['rounding_rejections']}
 if method=='Legacy-RoDeMLFS':return rodemlfs_fit(x,y)[0],{}
 if method=='RLBMLFS-notebook':return rlb_update(x,y),{}
 if method=='RLBMLFS-adapt':return select_rlbmlfs(x,y),{}
 if method=='MDFS-adapt':return select_mdfs(x,y),{}
 if method=='L21-RFS-adapt':return select_rfs_l21(x,y),{}
 if method=='Variance':return np.argsort(-sd,kind='stable'),{}
 raise ValueError(method)
def run(names,out,folds=5,protocol='cv5',methods=METHODS,full=False):
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
 existing=[json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
 done={(r['dataset'],r['fold'],r['method']) for r in existing if r['status']=='ok'}
 for name in names:
  X,Y,ids,hashes=load(name)
  if protocol=='cv5':
   p=np.random.default_rng(42).permutation(len(X));ss=np.array_split(p,5);splits=[(np.concatenate([ss[k] for k in range(5) if k!=i]),ss[i]) for i in range(5)]
  else:
   splits=[]
   for i in range(5):
    p=np.random.default_rng(42+i).permutation(len(X));k=int(.4*len(X));splits.append((p[:k],p[k:]))
  for j,(tr,te) in enumerate(splits[:folds]):
   x,z,y,yt,idx,sd=prep(X,Y,tr,te,name)
   for method in methods:
    if (name,j,method) in done:continue
    t=time.perf_counter()
    rec={'dataset':name,'fold':j,'method':method,'protocol':protocol,'n':len(X),'d':len(idx),'L':Y.shape[1],'source_sha256':hashes,'train_indices_hash':hashlib.sha256(ids[tr].astype('<i8').tobytes()).hexdigest(),'test_indices_hash':hashlib.sha256(ids[te].astype('<i8').tobytes()).hexdigest(),'retained_feature_indices':idx.tolist()}
    try:
     rk,diag=(np.arange(len(idx)),{}) if method=='AllFeatures' else rank(method,x,y,sd)
     assert len(rk)==len(idx) and len(set(rk))==len(idx)
     rec['selection_seconds']=time.perf_counter()-t;rec['diagnostics']=diag;rec['ranking_sha256']=hashlib.sha256(np.asarray(rk,dtype='<i8').tobytes()).hexdigest();rows=[]
     ratios=[1.] if method=='AllFeatures' else RATIOS if protocol=='cv5' else [.2]
     for ratio in ratios:
      k=min(len(idx),max(3,int(round(ratio*len(idx))))) if protocol=='cv5' else max(1,int(ratio*len(idx)))
      sel=rk[:k];metrics=evaluate_subset(x,y,z,yt,sel)
      rows.append({'classifier':'MLkNN','ratio':ratio,'k':k,**metrics})
      if protocol=='cv5' and ratio in [.2,.4] and name in NAMES[:10]:
       rows.append({'classifier':'Ridge','ratio':ratio,'k':k,**evaluate_subset_ridge(x,y,z,yt,sel)})
       rows.append({'classifier':'LogReg','ratio':ratio,'k':k,**logreg(x,y,z,yt,sel)})
     rec.update(status='ok',metrics=rows)
    except Exception as e:rec.update(status='failed',error=repr(e))
    with out.open('a') as f:f.write(json.dumps(rec,allow_nan=False)+'\n')
    print(name,j,method,rec['status'],round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',choices=NAMES,default=NAMES);p.add_argument('--folds',type=int,default=5);p.add_argument('--protocol',choices=['cv5','holdout40'],default='cv5');p.add_argument('--methods',nargs='+',choices=METHODS+['AllFeatures'],default=METHODS+['AllFeatures']);p.add_argument('--output',type=Path,default=ROOT/'04_Experiments/raw_results/confirmatory_cv5.jsonl');a=p.parse_args()
 run(a.datasets,a.output,a.folds,a.protocol,a.methods)
