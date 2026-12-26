"""Restore large raw records losslessly from the public gzip files."""
import gzip,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
for fn,r in json.loads((root/'RAW_LOGS_COMPRESSED.json').read_text()).items():
 c=(root/r['compressed']).read_bytes();assert hashlib.sha256(c).hexdigest()==r['compressed_sha256']
 b=gzip.decompress(c);assert hashlib.sha256(b).hexdigest()==r['sha256']
 dst=root/fn
 if dst.exists():
  # Do not overwrite new experimental results; existing result file must be exact
  # or explicitly moved before restoration.
  if hashlib.sha256(dst.read_bytes()).hexdigest()!=r['sha256']:print('Existing result differs, not overwritten:',fn);continue
 else:dst.write_bytes(b)
 print('Verified restored',fn)
