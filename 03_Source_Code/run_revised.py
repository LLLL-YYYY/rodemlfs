"""Portable end-to-end revised reproducibility entry point (Python 3 + Git/curl)."""
import argparse,os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parent;logs=root/'04_Experiments/logs';logs.mkdir(parents=True,exist_ok=True)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
p=argparse.ArgumentParser();p.add_argument('--skip-pdf',action='store_true');a=p.parse_args()
def run(script,*args,where=here):
 print('Running',script,flush=True)
 with (logs/('reproduction_'+Path(script).stem+'.log')).open('a') as f:
  subprocess.run([sys.executable,'-u',str(script),*args],cwd=where,stdout=f,stderr=subprocess.STDOUT,check=True)
run('restore_raw_logs.py')
run(root/'09_Datasets/download_datasets.py')
for s in ['exact_mm_oracle.py','run_confirmatory.py','official_health.py','ablation_exact.py','spectral_benchmark.py','run_bshg.py','stationarity_verified.py','full_langlog.py']:run(s)
run('audit_statistics.py')
