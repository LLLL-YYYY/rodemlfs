"""Evaluate the 2026 authors' BSHG function at the same fixed CV splits.
The pinned upstream file is fetched separately; never redistribute its source.
Only audited function definitions are loaded (unused external imports omitted).
"""
from run_confirmatory import *
import ast,subprocess
from scipy.spatial.distance import cdist
from numpy.linalg import inv
PIN='c20176956c846e4c731537a9c910cf837d825309'
UPSTREAM='https://github.com/MLFSGC/BSHG-for-multi-label-feature-selection'
def load_function(source):
 source=Path(source)
 if not source.exists():
  source.parent.parent.mkdir(parents=True,exist_ok=True);subprocess.run(['git','clone',UPSTREAM,str(source.parent)],check=True)
  subprocess.run(['git','-C',str(source.parent),'checkout','--detach',PIN],check=True)
 if sha(source)!=EXPECTED:raise ValueError("Unexpected upstream source hash")
 tree=ast.parse(source.read_text())
 funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ['_safe_ratio','hyper_l','bshg']]
 assert len(funcs)==3
 ns={'np':np,'cdist':cdist,'inv':inv}
 exec(compile(ast.Module(body=funcs,type_ignores=[]),str(source),'exec'),ns)
 return ns['bshg']
EXPECTED='be425375d975b3f1ba5cf31d50edf24fef0dbf63ecdfff35f5b576269dca8fbc'
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'09_Datasets/bshg_upstream/BSHG.py');p.add_argument('--datasets',nargs='+',choices=NAMES,default=NAMES);p.add_argument('--folds',type=int,default=5);p.add_argument('--output',type=Path,default=ROOT/'04_Experiments/raw_results/bshg_matched.jsonl');a=p.parse_args()
 f=load_function(a.source)
 done={(r['dataset'],r['fold']) for r in map(json.loads,a.output.read_text().splitlines()) if r.get('status')=='ok'} if a.output.exists() else set()
 for name in a.datasets:
  X,Y,ids,hashes=load(name);ss=np.array_split(np.random.default_rng(42).permutation(len(X)),5)
  for j in range(a.folds):
   if (name,j) in done:continue
   tr=np.concatenate([s for i,s in enumerate(ss) if i!=j]);te=ss[j];x,z,y,yt,idx,sd=prep(X,Y,tr,te,name)
   r=dict(dataset=name,fold=j,method='BSHG-author',source_sha256=hashes,train_indices_hash=hashlib.sha256(ids[tr].astype('<i8').tobytes()).hexdigest(),test_indices_hash=hashlib.sha256(ids[te].astype('<i8').tobytes()).hexdigest(),retained_feature_indices=idx.tolist(),upstream_commit=PIN,upstream_file_sha256=EXPECTED)
   try:
    xnn=x-x.min(0);xnn/=np.maximum(xnn.max(0),1e-12);np.random.seed(42+j)
    t=time.perf_counter();score=f(xnn,y);r['selection_seconds']=time.perf_counter()-t
    if not np.isfinite(score).all():raise ArithmeticError("Nonfinite author output")
    ix=np.argsort(-score,kind='stable')
    r['metrics']=[]
    for q in RATIOS:
     k=min(len(ix),max(3,int(round(q*len(ix)))));r['metrics'].append({'classifier':'MLkNN','ratio':q,'k':k,**evaluate_subset(x,y,z,yt,ix[:k])})
    r.update(status='ok')
   except Exception as e:r.update(status='failed',error=repr(e))
   with a.output.open('a') as g:g.write(json.dumps(r,allow_nan=False)+'\n')
   print(name,j,r['status'],r.get('selection_seconds'),flush=True)
if __name__=='__main__':main()
