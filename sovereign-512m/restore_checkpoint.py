"""Verify and restore the AURO checkpoint split archive without overwriting a model."""
import argparse,hashlib,json,os,re,shutil,tempfile,zipfile
from pathlib import Path,PurePosixPath
CHUNK=8*1024*1024
EXPECTED={'final.pt','final.pt.sha256','tokenizer.json','training-receipt.json','baseline-0.json','after-master.json'}
def digest_stream(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(CHUNK),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--verify-only',action='store_true');a=p.parse_args();m=json.loads(a.manifest.read_text());lane=m['lane'];assert re.fullmatch(r'continual-512m-(?:v6|pretrain-v6)',lane);parts=m['parts'];assert 1<=len(parts)<=20;a.root.mkdir(parents=True,exist_ok=True);target=a.root/'runs'/lane
 if target.exists() and not a.verify_only:raise FileExistsError(f'{target} already exists; refusing overwrite')
 with tempfile.TemporaryDirectory(prefix='auro-restore-',dir=a.root) as td:
  stage=Path(td);zip_path=stage/'checkpoint.zip';all_hash=hashlib.sha256()
  with zip_path.open('wb') as out:
   for i,entry in enumerate(parts):
    name=entry['name'];assert name==m['archive']+f'.part{i}' and Path(name).name==name;path=a.manifest.parent/name;assert path.stat().st_size==entry['bytes'];h=hashlib.sha256()
    with path.open('rb') as f:
     for b in iter(lambda:f.read(CHUNK),b''):h.update(b);all_hash.update(b);out.write(b)
    if h.hexdigest()!=entry['sha256']:raise ValueError('Part SHA256 mismatch: '+name)
  if all_hash.hexdigest()!=m['sha256']:raise ValueError('Joined archive SHA256 mismatch')
  with zipfile.ZipFile(zip_path) as z:
   files=z.infolist();names=set()
   for f in files:
    path=PurePosixPath(f.filename)
    if path.parts[:2]!=('runs',lane) or len(path.parts)!=3 or path.name not in EXPECTED or path.name in names or f.file_size>1_100_000_000:raise ValueError('Unexpected archive entry')
    names.add(path.name)
   if not {'final.pt','final.pt.sha256','tokenizer.json','training-receipt.json'}<=names:raise ValueError('Missing checkpoint files')
   if z.read(f'runs/{lane}/final.pt.sha256').decode().strip()!=m['checkpoint_sha256']:raise ValueError('Checkpoint sidecar mismatch')
   with z.open(f'runs/{lane}/final.pt') as f:
    if digest_stream(f)!=m['checkpoint_sha256']:raise ValueError('Checkpoint SHA256 mismatch')
   if not a.verify_only:
    output=stage/'model';output.mkdir()
    for f in files:
     with z.open(f) as source,(output/PurePosixPath(f.filename).name).open('wb') as dest:shutil.copyfileobj(source,dest,CHUNK)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError('Target created during restore; refusing overwrite')
    os.rename(output,target)
 print(json.dumps({'verified':True,'checkpoint_sha256':m['checkpoint_sha256'],'restored':None if a.verify_only else str(target)}))
if __name__=='__main__':main()
