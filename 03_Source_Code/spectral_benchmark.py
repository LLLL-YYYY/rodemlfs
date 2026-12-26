import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from algorithms.rodemlfs_exact import spectral_solve
import numpy as np
from scipy.linalg import eigh,solve
import time,json
from pathlib import Path
rng=np.random.default_rng(20261226)
def separate(X,D,B,H):
 n,d=X.shape;b,Q=eigh(B);V=H@Q;U=np.zeros_like(V);Dmat=np.diag(D)
 if d<=n:
  G=X.T@X
  for j,v in enumerate(b):U[:,j]=solve(v*G+Dmat,V[:,j],assume_a='pos')
 else:
  Di=1/D;G=(X*Di)@X.T
  for j,v in enumerate(b):
   db=Di*V[:,j];U[:,j]=db-Di*(X.T@solve(G+np.eye(n)/v,X@db,assume_a='pos'))
 return U@Q.T
rows=[]
for n,d,L in [(300,80,6),(500,250,15),(400,400,32),(200,800,40),(150,600,100)]:
 X=rng.normal(size=(n,d))/np.sqrt(n);D=np.exp(rng.normal(size=d));t=rng.normal(size=(L,L));B=t@t.T+np.eye(L);H=rng.normal(size=(d,L))
 for rep in range(7):
  res={};ref={}
  for mode,f in ([('spectral',spectral_solve),('separate',separate)] if rep%2==0 else [('separate',separate),('spectral',spectral_solve)]):
   sta=time.perf_counter();v=f(X,D,B,H);res[mode]=time.perf_counter()-sta;ref[mode]=v
  err=np.linalg.norm(ref['spectral']-ref['separate'])/(1+np.linalg.norm(ref['separate']));assert err<1e-8
  rows.append(dict(n=n,d=d,L=L,repeat=rep,relative_difference=err,**res))
print(json.dumps(rows,indent=2));Path('../04_Experiments/raw_results/exact_spectral_benchmark.json').write_text(json.dumps(rows,indent=2))
