from pathlib import Path
from hashlib import sha256
dest=Path('AURO-512M-SFT-v7.pt')
with dest.with_suffix('.tmp').open('wb') as out:
 total=sha256()
 for line in Path('parts.sha256').read_text().splitlines():
  expected,path=line.split()
  digest=sha256()
  with open(path,'rb') as f:
   for chunk in iter(lambda:f.read(1048576),b''):
    out.write(chunk);digest.update(chunk);total.update(chunk)
  if digest.hexdigest()!=expected:raise ValueError(path)
if total.hexdigest()!=Path('merged.sha256').read_text().split()[0]:raise ValueError('Invalid model')
if dest.exists(): raise FileExistsError(dest)
dest.with_suffix('.tmp').rename(dest)
print('Verified',dest)
