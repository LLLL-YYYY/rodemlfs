"""Independent full-dimensional public langlog run; fixed 5 folds, five budgets."""
from run_confirmatory import *
from run_bshg import load_function
OUT=ROOT/'04_Experiments/raw_results/confirmatory_full_langlog.jsonl'
done={(r['fold'],r['method']) for r in map(json.loads,OUT.read_text().splitlines()) if r.get('status')=='ok'} if OUT.exists() else set()
X,Y,ids,hashes=load('langlog',uncapped=True);ss=np.array_split(np.random.default_rng(42).permutation(len(X)),5)
source=ROOT/'09_Datasets/bshg_upstream/BSHG.py';bshg=load_function(source)
for j in range(5):
 tr=np.concatenate([s for i,s in enumerate(ss) if i!=j]);te=ss[j];x,z,y,yt,idx,sd=prep(X,Y,tr,te,'langlog',cap=None)
 for method in ['Exact-MM','RLBMLFS-notebook','BSHG-author','L21-RFS-adapt']:
  if (j,method)in done:continue
  r=dict(dataset='langlog',fold=j,n=len(X),d=len(idx),L=Y.shape[1],method=method,source_sha256=hashes,train_indices_hash=hashlib.sha256(ids[tr].astype('<i8').tobytes()).hexdigest(),test_indices_hash=hashlib.sha256(ids[te].astype('<i8').tobytes()).hexdigest(),retained_feature_indices=idx.tolist())
  try:
   t=time.perf_counter()
   if method=='BSHG-author':
    a=x-x.min(0);a/=np.maximum(a.max(0),1e-12);np.random.seed(42+j);ranked=np.argsort(-bshg(a,y),kind='stable')
   else:ranked,_=rank(method,x,y,sd)
   r['selection_seconds']=time.perf_counter()-t;r['metrics']=[]
   for q in RATIOS:
    k=min(len(idx),max(3,int(round(q*len(idx)))));r['metrics'].append({'ratio':q,'k':k,**evaluate_subset(x,y,z,yt,ranked[:k])})
   r.update(status='ok')
  except Exception as e:r.update(status='failed',error=repr(e))
  with OUT.open('a') as g:g.write(json.dumps(r,allow_nan=False)+'\n')
  print(j,method,r['status'],r.get('selection_seconds'),flush=True)
