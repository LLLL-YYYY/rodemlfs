import numpy as np
from scipy.linalg import eigh,solve_sylvester

def relative_residual(X,D,B,H,W):
    E=H-X.T@(X@W)@B-D[:,None]*W
    return np.linalg.norm(E)/(1+np.linalg.norm(H)),E

def certify(X,D,B,H,W,ratios=(.1,.3,.5)):
    residual,E=relative_residual(X,D,B,H,W)
    u=float(np.linalg.norm(E/np.sqrt(D[:,None])))
    r=u/np.sqrt(D);s=np.linalg.norm(W,axis=1);rk=np.argsort(-s,kind='stable')
    rows={}
    for q in ratios:
        k=min(len(s),max(1,round(q*len(s))))
        margin=float(np.min(np.maximum(s[rk[:k]]-r[rk[:k]],0))-np.max(s[rk[k:]]+r[rk[k:]])) if k<len(s) else None
        rows[str(q)]=dict(k=k,strict_margin=margin,certified=(margin>0 if margin is not None else True))
    return dict(normalized_residual=float(residual),weighted_residual=u,upper_quadratic_gap=.5*u*u,max_row_radius=float(r.max()),rank_certificates=rows)

def schur_generic(X,D,B,H):
    # exact equivalent transformed Sylvester (generic double Schur solver)
    n,d=X.shape;b,Q=eigh(B);t=1/np.sqrt(D);Z=X*t;C=(H*t[:,None])@Q
    C1=C/b[None,:];V=np.diag(1/b)
    if d<=n:
        U=solve_sylvester(Z.T@Z,V,C1)
    else:
        A=solve_sylvester(Z@Z.T,V,Z@C)
        U=C-Z.T@A
    return (U@Q.T)*t[:,None],dict()

def pcg(X,D,B,H,tol=1e-10,max_iter=300):
    n,d=X.shape;b,Q=eigh(B);t=1/np.sqrt(D);Z=X*t;C=(H*t[:,None])@Q
    def mv(U):return U+(Z.T@(Z@U))*b[None,:]
    diag=1+(Z*Z).sum(0)[:,None]*b[None,:]
    U=np.zeros_like(C);R=C.copy();V=R/diag;P=V.copy();rz=np.sum(R*V,axis=0)
    base=1+np.linalg.norm(C,axis=0);hist=[]
    for i in range(max_iter):
        nrm=np.linalg.norm(R,axis=0)/base;active=nrm>tol
        if not np.any(active):break
        P[:,~active]=0;AP=mv(P)
        pp=np.sum(P*AP,axis=0);alpha=np.divide(rz,pp,out=np.zeros_like(rz),where=active&(pp>0))
        U+=P*alpha;R-=AP*alpha
        if (i+1)%25==0:R=C-mv(U)
        V=R/diag;rz1=np.sum(R*V,axis=0);beta=np.divide(rz1,rz,out=np.zeros_like(rz),where=active&(rz>0))
        P=V+P*beta;rz=rz1;hist.append(float(np.max(nrm)))
    rr=float(np.max(np.linalg.norm(C-mv(U),axis=0)/base))
    return (U@Q.T)*t[:,None],dict(iterations=len(hist),transformed_max_residual=rr,converged=rr<=tol)
