"""Recompute supplied historical metrics and new matched data-level statistics."""
from pathlib import Path
import json, math
import numpy as np,pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata, studentized_range
ROOT=Path(__file__).resolve().parents[1];EXP=ROOT/'04_Experiments';RAW=EXP/'raw_results'
METRICS=['HL','OE','RL','AP','MaF1','MiF1']
def holm(p):
 p=np.asarray(p);ix=np.argsort(p);a=np.empty(len(p));a[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))));return a
def summary(df,proposed,filename):
 counts=df.groupby(['dataset','method']).size().unstack()
 assert not counts.isna().any().any() and counts.nunique().max()==1 and len(set(counts.stack()))==1,counts
 ds=df.groupby(['dataset','method'])[METRICS].mean();means=ds.groupby('method').mean();rank=pd.DataFrame(index=means.index,columns=METRICS);records=[]
 for met in METRICS:
  t=ds[met].unstack();sign=-1 if met in METRICS[:3] else 1
  r=t.rank(axis=1,ascending=sign<0,method='average').mean();rank[met]=r
  fr=friedmanchisquare(*[t[m] for m in t]);base=[]
  rng=np.random.default_rng(20261226)
  for m in t:
   if m==proposed:continue
   diff=(t[proposed]-t[m]).to_numpy()*sign
   p=wilcoxon(diff,alternative='two-sided').pvalue if np.any(diff) else 1.
   boots=diff[rng.integers(0,len(diff),(20000,len(diff)))].mean(1)
   base.append(dict(metric=met,n_datasets=len(t),friedman_stat=fr.statistic,friedman_p=fr.pvalue,proposed_avg_rank=r[proposed],baseline=m,baseline_avg_rank=r[m],mean_gain=diff.mean(),wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),wilcoxon_p=p,ci95_lo=np.quantile(boots,.025),ci95_hi=np.quantile(boots,.975),cohen_d=diff.mean()/diff.std(ddof=1) if diff.std(ddof=1)>0 else 0.))
  for v,p in zip(base,holm([v['wilcoxon_p'] for v in base])):v['holm_p']=p
  records+=base
 for v,p in zip(records,holm([v['wilcoxon_p'] for v in records])):v['holm_all_metrics_p']=p
 pd.DataFrame(records).to_csv(EXP/(filename+'_tests.csv'),index=False)
 means.to_csv(EXP/(filename+'_means.csv'));rank.to_csv(EXP/(filename+'_ranks.csv'))
 cd=float(studentized_range.ppf(.95,len(means),np.inf)/np.sqrt(2)*np.sqrt(len(means)*(len(means)+1)/(6*len(counts))))
 print(filename,'datasets',len(counts),'CD',cd,'\n',means.to_string(), '\n',rank.to_string())
 return means,rank,records
def fresh():
 rows=[json.loads(l) for l in (RAW/'confirmatory_cv5.jsonl').read_text().splitlines()]
 ok=[r for r in rows if r['status']=='ok']; keys={(r['dataset'],r['method'],r['fold']) for r in ok}
 assert len(ok)==len(keys)==17*5*8,(len(ok),len(keys))
 # All methods within each split must use identical data and features.
 for _,rr in pd.DataFrame(ok).groupby(['dataset','fold']):
  for field in ['source_sha256','train_indices_hash','test_indices_hash','retained_feature_indices']:
   assert len(set(map(str,rr[field])))==1
 bshg=RAW/'bshg_matched.jsonl'
 if bshg.exists():
  b=[json.loads(l) for l in bshg.read_text().splitlines()]
  assert len(b)==len({(r['dataset'],r['fold']) for r in b})==85 and all(r['status']=='ok' for r in b)
  known={(r['dataset'],r['fold']):r for r in ok if r['method']=='Exact-MM'}
  for r in b:
   for field in ['source_sha256','train_indices_hash','test_indices_hash','retained_feature_indices']:
    assert r[field]==known[r['dataset'],r['fold']][field]
  ok+=b
 df=pd.DataFrame([dict(dataset=r['dataset'],fold=r['fold'],method=r['method'],runtime_s=r['selection_seconds'],**m) for r in ok for m in r['metrics']])
 df.to_csv(RAW/'confirmatory_cv5_metrics.csv',index=False)
 for clf in ['MLkNN','Ridge','LogReg']:
  a=df[(df.classifier==clf)&(df.method!='AllFeatures')]
  summary(a,'Exact-MM','confirmatory_'+clf)
 print('All features reference:\n',df[df.method=='AllFeatures'].groupby('classifier')[METRICS].mean())
if __name__=='__main__':
 fresh()
