"""Revised exact MM: smooth row norms, positive ridge, feasible graph, direct SPD label spectral solve.

No previously recorded metric is attributed to this corrected implementation.
"""
import numpy as np
from scipy.linalg import eigh, solve
from algorithms.rodemlfs import _compute_feature_corr, _compute_label_prior, _compute_label_weights, _project_simplex

def project(S):
    L=len(S)
    if L<2: raise ValueError("At least two labels are required")
    out=np.zeros_like(S)
    for a in range(L):
        mask=np.arange(L)!=a
        out[a,mask]=_project_simplex(S[a,mask])
    return out

def spectral_solve(X,D,B,H):
    """Solve X.T X W B + diag(D) W = H, exploiting d or n dimension."""
    n,d=X.shape
    w,Q=eigh(B)
    assert w.min()>0 and D.min()>0
    t=1/np.sqrt(D); Z=X*t
    C=(H*t[:,None])@Q
    if d<=n:
        a,P=eigh(Z.T@Z); a=np.maximum(a,0)
        U=P@((P.T@C)/(1+a[:,None]*w[None,:]))
    else:
        a,P=eigh(Z@Z.T); a=np.maximum(a,0)
        U=C-Z.T@(P@((P.T@(Z@C))* (w[None,:]/(1+a[:,None]*w[None,:]))))
    return (U@Q.T)*t[:,None]

def fit(X,Y,lam1=.1,lam2=.5,lam3=.5,gamma=1.,sigma=1.,delta=.5,tau=.25,eta=1e-6,ridge=1e-6,max_iter=30,tol=1e-5,return_history=False,trace_stationarity=False):
    X=np.asarray(X,float);Y=np.asarray(Y,float)
    n,d=X.shape;L=Y.shape[1]
    if L<2 or min(gamma,sigma,delta,eta,ridge)<=0 or min(lam1,lam2,lam3)<0:raise ValueError("Invalid parameter")
    R=_compute_feature_corr(X);S0=_compute_label_prior(Y);S=project(S0);omega=_compute_label_weights(Y,tau)
    A=X.T@X if d<=n else None
    W=solve(A+max(1.,.01*np.trace(A)/d)*np.eye(d),X.T@Y,assume_a='pos') if d<=n else X.T@solve(X@X.T+np.eye(n),Y,assume_a='pos')
    def obj(W,S):
        F=X@W;E=F-Y;r=np.sqrt(np.sum(W*W,axis=1)+eta**2)
        Ss=(S+S.T)/2;Lap=np.diag(Ss.sum(1))-Ss
        return float(.5*sigma**2*np.sum(np.log1p((E/sigma)**2)*omega)+.5*lam1*np.sum(F*(F@Lap))+.5*lam2*r@(R@r)+lam3*np.log1p(np.sum(W*W,axis=1)/delta**2).sum()+.5*gamma*np.sum((S-S0)**2)+.5*ridge*np.sum(W*W))
    def stationarity(W,S):
        F=X@W;E=F-Y;r2=np.sum(W*W,axis=1);r=np.sqrt(r2+eta**2)
        Ss=(S+S.T)/2;Lap=np.diag(Ss.sum(1))-Ss
        grad=X.T@((E/(1+(E/sigma)**2))*omega+lam1*(F@Lap))+(ridge+lam2*(R@r)/r+2*lam3/(delta**2+r2))[:,None]*W
        fn=np.sum(F*F,axis=0);dist=np.maximum(fn[:,None]+fn[None,:]-2*F.T@F,0)
        gs=gamma*(S-S0)+lam1/4*dist
        return {"w_gradient":float(np.linalg.norm(grad)),"s_projected_gradient":float(np.linalg.norm(S-project(S-gs)))}
    history=[obj(W,S)];residuals=[];relative=[];rejected=0
    station=[stationarity(W,S)] if trace_stationarity else []
    steps=[]
    for _ in range(max_iter):
        F=X@W;E=F-Y;Yt=F-E/(1+(E/sigma)**2)
        r2=np.sum(W*W,axis=1);r=np.sqrt(r2+eta**2)
        D=ridge+lam2*(R@r)/r+2*lam3/(delta**2+r2)
        Ss=(S+S.T)/2;Lap=np.diag(Ss.sum(1))-Ss;B=np.diag(omega)+lam1*Lap;H=X.T@(Yt*omega)
        Wn=spectral_solve(X,D,B,H)
        residual=float(np.linalg.norm(X.T@(X@Wn)@B+D[:,None]*Wn-H)/(1+np.linalg.norm(H)))
        if residual>1e-7:raise ArithmeticError(f"Linear residual {residual}")
        Fn=X@Wn;fn=np.sum(Fn*Fn,axis=0);dist=np.maximum(fn[:,None]+fn[None,:]-2*Fn.T@Fn,0)
        Sn=project(S0-lam1/(4*gamma)*dist)
        val=obj(Wn,Sn)
        if val>history[-1]+1e-10*max(1,abs(history[-1])):raise ArithmeticError(f"Objective increase {val-history[-1]}")
        if val>history[-1]:rejected+=1;break
        rel=max(np.linalg.norm(Wn-W)/(1+np.linalg.norm(W)),np.linalg.norm(Sn-S)/(1+np.linalg.norm(S)))
        steps.append(float(np.linalg.norm(Wn-W)))
        W,S=Wn,Sn;history.append(val);residuals.append(residual);relative.append(float(rel))
        if trace_stationarity:station.append(stationarity(W,S))
        if rel<tol:break
    scores=np.linalg.norm(W,axis=1);ranking=np.argsort(-scores,kind="stable")
    if return_history:return ranking,scores,{"history":history,"linear_residuals":residuals,"relative":relative,"rounding_rejections":rejected,"S":S,"W":W,"stationarity":station,"w_steps":steps}
    return ranking,scores
