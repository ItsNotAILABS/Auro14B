import torch as t,torch.nn.functional as F,json,hashlib,time,sys,os
from pathlib import Path
from collections import defaultdict
t.set_num_threads(6)
t.manual_seed(907)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
base='AURO-512M-SFT-v7.pt'
def load(path):return t.load(path,map_location='cpu',weights_only=True,mmap=True)
def forward(w,ids):
 E=w['token_embedding.weight']
 x=F.embedding(ids,E);b,n,_=x.shape
 angle=t.arange(n)[:,None]*(10000**(-t.arange(0,32,2)/32))
 co,si=angle.cos(),angle.sin()
 for l in range(18):
  def get(k):return w[f'layers.{l}.{k}.weight']
  z=F.rms_norm(x,(1536,),get('attention_norm'),1e-5)
  def project(k):
   a=F.linear(z,get('attention.'+k)).view(b,n,-1,32).transpose(1,2)
   if k!='value':
    u,v=a[...,::2],a[...,1::2]
    a=t.stack([u*co-v*si,u*si+v*co],-1).flatten(-2)
   return a if k=='query' else a.repeat_interleave(2,1)
  out=F.scaled_dot_product_attention(*map(project,('query','key','value')),is_causal=True)
  x=x+F.linear(out.transpose(1,2).reshape(b,n,-1),get('attention.output'))
  h=F.rms_norm(x,(1536,),get('mlp_norm'),1e-5)
  x=x+F.linear(F.silu(F.linear(h,get('mlp.gate')))*F.linear(h,get('mlp.up')),get('mlp.down'))
 return F.linear(F.rms_norm(x,(1536,),w['final_norm.weight'],1e-5),E)
def loss(w,r):
 a=t.tensor(r['ids'])
 z=forward(w,a[:-1][None])[0,r['mask']:]
 return F.cross_entropy(z,a[1+r['mask']:])
def weights(src):
 return {k:v.float().requires_grad_() for k,v in src['model'].items() if k!='lm_head.weight'}
def main():
 assert sha(base)==Path('merged.sha256').read_text().split()[0]
 path=sys.argv[2] if len(sys.argv)>2 else base
 src=load(path);w=weights(src)
 count=sum(v.numel() for v in w.values());assert count==512024064
 print('trainable',count,len(w),flush=True)
 opt=t.optim.Adafactor(w.values(),lr=.0009,weight_decay=0.,foreach=False)
 groups=defaultdict(list)
 for line in open('tokens.jsonl'):
  r=json.loads(line)
  if r['s']=='train':groups[r['d']].append(r)
 seq=['finance','coding','en','es','finance','coding','fr','de']
 seen=defaultdict(int);log=[]
 if path!=base:
  assert src['data']==sha('tokens.jsonl')
  opt.load_state_dict(src['optimizer']);log=src['log']
  for row in log:seen[row['domain']]+=1
 for step in range(len(log)+1,int(sys.argv[1])+1):
  tic=time.time();d=seq[(step-1)%len(seq)];r=groups[d][seen[d]%len(groups[d])];seen[d]+=1
  opt.zero_grad(set_to_none=True)
  cost=loss(w,r);cost.backward()
  assert all(p.grad is not None for p in w.values())
  norm=t.nn.utils.clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True)
  opt.step();opt.zero_grad(set_to_none=True)
  log.append(dict(step=step,domain=d,source=r['h'],nll=cost.item(),gradient_norm=norm.item(),targets=len(r['ids'])-1-r['mask'],seconds=time.time()-tic))
  print(log[-1],flush=True)
  if step in (2,8,16,32) or step%64==0 or step==int(sys.argv[1]):
   m={k:v.detach().half() for k,v in w.items()}
   m['lm_head.weight']=m['token_embedding.weight']
   ck=dict(model=m,model_config=dict(src['model_config'],model_id='AURO-512M-v9-'+str(step)),optimizer=opt.state_dict(),log=log,data=sha('tokens.jsonl'),parent=Path('merged.sha256').read_text().split()[0],tokenizer=sha('tokenizer.json'))
   t.save(ck,'new.tmp');os.replace('new.tmp',f'step{step}.pt');del ck,m
   print('saved',step,flush=True)
if __name__=='__main__':main()
