"""Verify and materialize the public replication package. No network or execution."""
import argparse, hashlib, json, shutil, zipfile
from pathlib import Path, PurePosixPath
P=Path(__file__).resolve().parent
R=P.parent
p=argparse.ArgumentParser()
p.add_argument('--destination',required=True,type=Path)
a=p.parse_args()
D=a.destination.resolve()
if D.exists():raise FileExistsError('Choose a new directory; historical results are not overwritten')
M=json.loads((P/'ARCHIVE_MANIFEST.json').read_text())
for r in M:
 f=P/r['file'];assert f.stat().st_size==r['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256'],f.name
D.mkdir(parents=True)
for name in ('03_Source_Code','04_Experiments','09_Datasets'):
 shutil.copytree(R/name,D/name,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile(R/'RAW_LOGS_COMPRESSED.json',D/'RAW_LOGS_COMPRESSED.json')
for r in M:
 with zipfile.ZipFile(P/r['file']) as z:
  assert z.testzip() is None and len(z.namelist())==r['entries']
  for n in z.namelist():
   q=PurePosixPath(n);assert not q.is_absolute() and '..' not in q.parts and not n.endswith('/')
   path=D.joinpath(*q.parts);path.parent.mkdir(parents=True,exist_ok=True)
   data=z.read(n)
   if path.exists():assert path.read_bytes()==data,'conflicting file: '+str(q)
   else:path.write_bytes(data)
  print('Verified and extracted',r['file'],r['entries'])
print('Ready:',D)
