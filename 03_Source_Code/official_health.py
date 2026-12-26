"""Fixed public Health split from the authors' notebook: test field is 2000 training, train field is 3000 test.
Equal feature quota floor(0.2*d), no cap or subsampling; exact and published updates share protocol.
"""
from run_confirmatory import *
from evaluation.metrics import MLkNNClassifier
from sklearn.metrics import zero_one_loss
p=DATA/'Health.mat';a=loadmat(p)
X=a['test'][0][0].T.astype(float);Y=(a['test'][0][1].T>0).astype(float)
Z=a['train'][0][0].T.astype(float);T=(a['train'][0][1].T>0).astype(float)
# The authors' notebook uses the provided feature scale; common train-only z-scaling for
# Exact-MM and classifier, minmax for notebook update. Not original published score.
valid=X.std(0)>1e-12;X=X[:,valid];Z=Z[:,valid];mu=X.mean(0);sd=X.std(0);x=(X-mu)/sd;z=(Z-mu)/sd
out=ROOT/'04_Experiments/raw_results/official_health_matched.jsonl'
done={(r['noise'],r['method']) for r in map(json.loads,out.read_text().splitlines()) if r['status']=='ok'} if out.exists() else set()
for noise in [0,.15,.2,.3,.4,.5]:
 if noise==0: yn=Y;file=p
 else:
  file=DATA/('Y_Health_'+str(noise)+'%.mat')
  if not file.exists():print('MISSING',file.name,flush=True);continue
  yn=loadmat(file)['Y'];yn=(yn>0).astype(float)
  if yn.shape!=Y.shape:
   if yn.T.shape==Y.shape:yn=yn.T
   else:raise ValueError((file,yn.shape,Y.shape))
 for method in ['Exact-MM','RLBMLFS-notebook','Legacy-RoDeMLFS']:
  if (noise,method) in done:continue
  t=time.perf_counter();r=dict(noise=noise,method=method,source_sha256=sha(file),n_train=len(x),n_test=len(z),d=x.shape[1],L=Y.shape[1],k=int(.2*x.shape[1]))
  try:
   rk,diag=rank(method,x,yn,sd);sel=rk[:r['k']];clf=MLkNNClassifier().fit(x[:,sel],yn);s=clf.predict_proba(z[:,sel]);pred=(s>=.5).astype(float)
   r.update(status='ok',**compute_metrics(T,s),zero_one=float(zero_one_loss(T,pred)),one_error_pred=float(np.mean(T[np.arange(len(T)),np.argmax(pred,axis=1)]==0)),seconds=time.perf_counter()-t,diagnostics=diag,actual_flip_fraction=float(np.mean(yn!=Y)))
  except Exception as e:r.update(status='failed',error=repr(e))
  with out.open('a')as f:f.write(json.dumps(r,allow_nan=False)+'\n')
  print(noise,method,r['status'],flush=True)
