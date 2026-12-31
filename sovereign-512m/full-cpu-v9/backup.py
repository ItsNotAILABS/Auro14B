"""Lossless AURO FP16 deltas. Requires original v7 parent and torch>=2.6."""
import torch as t, numpy as np, io,sys,hashlib,json,zipfile,os,time
from pathlib import Path
t.set_num_threads(1)
def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return t.load(p,weights_only=True,mmap=True,map_location='cpu')
def fingerprint(w):
 h=hashlib.sha256()
 for k,v in sorted(w.items()):
  if k!='lm_head.weight':h.update(k.encode());h.update(v.numpy().tobytes())
 return h.hexdigest()
parent='AURO-512M-SFT-v7.pt'
def restore(p,output=None):
 with zipfile.ZipFile(p) as z:
  meta=json.loads(z.read('manifest.json'))
  if sha(parent)!=meta['parent']:raise ValueError('Wrong v7 parent')
  ck=t.load(io.BytesIO(z.read('resume.pt')),map_location='cpu',weights_only=True)
  w=load(parent)['model'];w.pop('lm_head.weight',None)
  for k,v in w.items():
   a=v.numpy().view('<u2')
   delta=np.frombuffer(z.read(k),dtype='<u2').reshape(a.shape)
   np.add(a,delta,out=a)
  if fingerprint(w)!=meta['weights']:raise ValueError('Weight mismatch')
  w['lm_head.weight']=w['token_embedding.weight'];ck['model']=w
  if output:t.save(ck,output)
  print('Reload verified',meta['weights'],flush=True)
def save(step,dest):
 p=f'step{step}.pt'
 while not Path(p).exists():time.sleep(3)
 ck=load(p);w=ck.pop('model');base=load(parent)['model']
 if sha(parent)!=ck['parent']:raise ValueError('Wrong parent')
 meta=dict(parent=ck['parent'],weights=fingerprint(w),step=step,updates=ck['log'],changed={})
 with zipfile.ZipFile(dest+'.tmp','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  b=io.BytesIO();t.save(ck,b);z.writestr('resume.pt',b.getvalue())
  for k,v in w.items():
   if k=='lm_head.weight':continue
   if not t.isfinite(v).all():raise ValueError(k)
   delta=v.numpy().view('<u2')-base[k].numpy().view('<u2')
   meta['changed'][k]=int(np.count_nonzero(delta))
   z.writestr(k,delta.tobytes())
  z.writestr('manifest.json',json.dumps(meta))
  for name in ['backup.py','tokenizer.json','full.py','merged.sha256','prepare.py','encode.mjs','runtime.mjs','simd.mjs','simd-bytes.mjs','tokens.jsonl']:z.write(name)
 os.replace(dest+'.tmp',dest)
 meta.update(archive=sha(dest),total_changed=sum(meta['changed'].values()))
 Path(f'receipt{step}.json').write_text(json.dumps(meta,indent=2))
 print(step,meta['total_changed'],len(meta['changed']),os.path.getsize(dest),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='restore':restore(sys.argv[2],sys.argv[3])
 else:
  save(int(sys.argv[1]),sys.argv[2])
  restore(sys.argv[2])
