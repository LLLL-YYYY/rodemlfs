"""Fetch the 17 specified public datasets; reject HTTP error pages and hash mismatches."""
import argparse, hashlib, pathlib, subprocess, concurrent.futures, json
OUT=pathlib.Path(__file__).resolve().parent
BASE="https://raw.githubusercontent.com/mrapp-ke/Boomer-Datasets/main"
MEDIA="https://media.githubusercontent.com/media/mrapp-ke/Boomer-Datasets/main"
REPO="https://raw.githubusercontent.com/FarajiMohammad/RLBMLFS/main"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch(name,dest,want=None):
 sub="toy-datasets/" if name.startswith("flags.") else ""
 url=(MEDIA if name.endswith(".arff") else BASE)+"/"+sub+name if not name.endswith(".mat") else REPO+"/"+name.replace("%","%25")
 path=dest/name
 if path.is_file() and (want is None or digest(path)==want):return name,digest(path)
 tmp=path.with_suffix(path.suffix+".download")
 subprocess.run(["curl","-fLsS","--retry","3","--retry-delay","2","--max-time","180",url,"-o",str(tmp)],check=True)
 got=digest(tmp)
 if want and got!=want:raise ValueError(f"{name} checksum mismatch: {got} != {want}")
 if name.endswith(".arff") and b"@relation" not in tmp.read_bytes()[:65536].lower():raise ValueError(name+" not ARFF")
 if name.endswith(".xml") and b"<labels" not in tmp.read_bytes():raise ValueError(name+" not XML")
 if name.endswith(".mat") and not tmp.read_bytes().startswith(b"MATLAB"):raise ValueError(name+" not MAT")
 tmp.replace(path);return name,got
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--data-dir",type=pathlib.Path,default=OUT/"data");a=p.parse_args();a.data_dir.mkdir(parents=True,exist_ok=True)
 checks={n:h for h,n in (l.split() for l in (OUT/"checksums.txt").read_text().splitlines() if l.strip())}
 checks.update({"Health.mat":"cc1a64115bfdfc715a6a649da06e234ce8c0eca874213ec8966dd608e9377ff1",**{"Y_Health_0.15%.mat":"1da0f9ca3dc95510c8f0032a387c05f96a9f058e0852cb1e12ed0d8e8853e96e","Y_Health_0.2%.mat":"98446a633134fa8d968b4c07475ba80570c4a9d3986dcf8093480a9829180e3a","Y_Health_0.3%.mat":"7b4ed23dcf9edbe2206ac4b5ef7cf1b92d72877597d9c9f6df0fe532123b3636","Y_Health_0.4%.mat":"97057f2c2384e3de3e03e2220f3cd132ec9d0cb028d297172639af26def594a5","Y_Health_0.5%.mat":"82b4c3bc70b4eb66b25c8b5af83bb39f098cfffb6d607fe6badca1ab2c1e8a57"}})
 failures={};results={}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  fut={pool.submit(fetch,n,a.data_dir,h):n for n,h in checks.items()}
  for f in concurrent.futures.as_completed(fut):
   try:n,h=f.result();results[n]=h;print("OK",n,h,flush=True)
   except Exception as e:failures[fut[f]]=str(e);print("ERROR",fut[f],e,flush=True)
 (a.data_dir/"download_manifest.json").write_text(json.dumps({"sha256":results,"errors":failures},indent=2))
 if failures:raise SystemExit(1)
