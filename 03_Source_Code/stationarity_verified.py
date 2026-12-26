from run_confirmatory import *
from scipy.optimize import check_grad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=ROOT/'04_Experiments/raw_results/exact_stationarity.json'
records=[]
for name in ['flags','emotions','yeast','birds']:
 X,Y,ids,hashes=load(name);ss=np.array_split(np.random.default_rng(42).permutation(len(X)),5)
 tr=np.concatenate(ss[1:]);te=ss[0];x,z,y,yt,idx,sd=prep(X,Y,tr,te,name)
 _,_,a=fit(x,y,return_history=True,trace_stationarity=True,max_iter=35,tol=0)
 assert np.all(np.diff(a['history'])<=0)
 rec=dict(dataset=name,fold=0,n_train=len(x),d=x.shape[1],L=y.shape[1],source_sha256=hashes,objective=a['history'],stationarity=a['stationarity'],w_steps=a['w_steps'],linear_residuals=a['linear_residuals'])
 records.append(rec);print(name,len(a['history'])-1,a['stationarity'][0],a['stationarity'][-1],flush=True)
out.write_text(json.dumps(records,indent=2))
fig,ax=plt.subplots(1,2,figsize=(8.6,3.5))
for r in records:
 g=np.array([q['w_gradient'] for q in r['stationarity']]);s=np.array(r['w_steps'])
 ax[0].semilogy(np.arange(len(g)),np.maximum(g,1e-15),label=r['dataset'])
 ax[1].semilogy(np.arange(1,len(s)+1),np.maximum(s,1e-15),label=r['dataset'])
for x,l in zip(ax,[r'$\|\nabla_W J\|_F$',r'$\|W^{t+1}-W^t\|_F$']):
 x.set(xlabel='Iteration',ylabel=l);x.grid(alpha=.2);x.legend(fontsize=8)
fig.tight_layout();(ROOT/'figures').mkdir(exist_ok=True);fig.savefig(ROOT/'figures/exact_stationarity.pdf')
