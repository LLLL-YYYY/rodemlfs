"""Fixed six-source component ablation with the revised objective and train-only preprocessing."""
from run_confirmatory import *
OUT=ROOT/'04_Experiments/raw_results/confirmatory_ablation.jsonl'
done={(r['dataset'],r['fold'],r['method']) for r in map(json.loads,OUT.read_text().splitlines()) if r.get('status')=='ok'} if OUT.exists() else set()
variants={'Full':{},'No graph':{'lam1':0},'No decorrelation':{'lam2':0},'No log-sparsity':{'lam3':0},'Uniform labels':{'tau':0},'Quadratic limit':{'sigma':1e6}}
for name in ['flags','emotions','chd-49','birds','scene','yeast']:
 X,Y,ids,hashes=load(name);ss=np.array_split(np.random.default_rng(42).permutation(len(X)),5)
 for j in range(5):
  tr=np.concatenate([s for i,s in enumerate(ss) if i!=j]);te=ss[j];x,z,y,yt,idx,sd=prep(X,Y,tr,te,name)
  k=min(x.shape[1],max(3,int(round(.2*x.shape[1]))))
  for variant,args in variants.items():
   if (name,j,variant) in done:continue
   r={'dataset':name,'fold':j,'method':variant,'ratio':.2,'k':k,'sha256':hashes,'tr_hash':hashlib.sha256(ids[tr].astype('<i8').tobytes()).hexdigest(),'te_hash':hashlib.sha256(ids[te].astype('<i8').tobytes()).hexdigest()}
   try:
    rk,_,diag=fit(x,y,return_history=True,**args)
    r.update(status='ok',**evaluate_subset(x,y,z,yt,rk[:k]),iterations=len(diag['history'])-1)
   except Exception as e:r.update(status='failed',error=repr(e))
   with OUT.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
   print(name,j,variant,r['status'],flush=True)
