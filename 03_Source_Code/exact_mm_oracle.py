from algorithms.rodemlfs_exact import fit,spectral_solve
import numpy as np
rng=np.random.default_rng(20261226)
maxerr=0.;maxrise=0.;cases=0
for n,d in [(10,5),(5,10),(15,15),(12,30)]:
 for L in [2,4,7]:
  for j in range(5):
   X=rng.normal(size=(n,d));D=np.exp(rng.normal(size=d));T=rng.normal(size=(L,L));B=T.T@T+np.eye(L);H=rng.normal(size=(d,L))
   u=spectral_solve(X,D,B,H)
   v=np.linalg.solve(np.kron(B,X.T@X)+np.kron(np.eye(L),np.diag(D)),H.ravel(order='F')).reshape((d,L),order='F')
   err=np.linalg.norm(u-v)/(1+np.linalg.norm(v));assert err<1e-9;maxerr=max(maxerr,err)
   Y=(rng.random((n,L))<np.linspace(.1,.8,L)).astype(float)
   _,_,a=fit(X,Y,return_history=True)
   assert np.max(np.abs(a['S'].sum(1)-1))<1e-12 and np.all(a['S']>=0) and np.all(np.diag(a['S'])==0)
   assert np.all(np.diff(a['history'])<=0)
   maxrise=max(maxrise,np.max(np.diff(a['history']),initial=0));cases+=1
print({"cases":cases,"max_relative_direct_solve_difference":maxerr,"max_objective_rise":maxrise})
