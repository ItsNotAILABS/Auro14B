"""Join verified standalone v9 shards without overwriting existing weights."""
import hashlib,os
from pathlib import Path
dest=Path('AURO-v9-full-20.pt')
if dest.exists():raise FileExistsError(dest)
tmp=Path('AURO-v9-full-20.partial')
h=hashlib.sha256()
with tmp.open('xb') as out:
 for row in Path('full-parts.sha256').read_text().splitlines():
  digest,p=row.split()
  check=hashlib.sha256()
  with open(p,'rb') as src:
   for b in iter(lambda:src.read(1<<20),b''):
    out.write(b);h.update(b);check.update(b)
  if check.hexdigest()!=digest:raise ValueError('Wrong part '+p)
 out.flush();os.fsync(out.fileno())
if h.hexdigest()!=Path('full.sha256').read_text().split()[0]:raise ValueError('Wrong combined checkpoint')
tmp.rename(dest)
print('Verified',dest,h.hexdigest())
