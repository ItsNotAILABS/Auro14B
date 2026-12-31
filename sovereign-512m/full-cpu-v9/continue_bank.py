"""Train from a verified domain checkpoint on an interleaved stream. Limit is cumulative."""
from full import *
import subprocess
def train(path,end):
 bank=json.load(open('bank.json'))
 for lang in ('en','es','pt','fr'):
  if sha(lang+'.bank')!=bank[lang]['bank']:raise ValueError('bank mismatch')
 ck=load(path)
 assert ck['tokenizer']==sha('tokenizer.json')
 w=weights(ck)
 assert sum(p.numel() for p in w.values())==512024064
 opt=t.optim.Adafactor(w.values(),lr=.0009,weight_decay=0.,foreach=False)
 opt.load_state_dict(ck['optimizer'])
 start=ck.get('bank_cursor',0)
 if not start<end<=2200000:raise ValueError('range')
 if start and ck['bank_hash']!=sha('bank.json'):raise ValueError('source drift')
 proc=subprocess.Popen(['node','stream.mjs',str(start),str(end)],stdout=subprocess.PIPE,text=True)
 targets=ck.get('bank_targets',0)
 interval=int(os.getenv('SAVE_EVERY','64'))
 assert interval>0
 for i,line in enumerate(proc.stdout,start+1):
  r=json.loads(line);assert r['i']==i-1
  opt.zero_grad(set_to_none=True)
  cost=loss(w,dict(ids=r['ids'],mask=0));cost.backward()
  assert all(v.grad is not None for v in w.values())
  norm=t.nn.utils.clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True)
  opt.step();opt.zero_grad(set_to_none=True)
  targets+=len(r['ids'])-1
  print(json.dumps(dict(cursor=i,page=r['page'],lang=r['d'],source=r['h'],targets=targets,nll=cost.item(),norm=norm.item())),flush=True)
  if i%interval==0 or i==end:
   m={k:v.detach().half() for k,v in w.items()}
   m['lm_head.weight']=m['token_embedding.weight']
   data={k:ck[k] for k in ['data','tokenizer','parent','log']}
   data.update(model=m,optimizer=opt.state_dict(),model_config=dict(ck['model_config'],model_id='AURO-512M-v9-bank-'+str(i)),bank_cursor=i,bank_targets=targets,bank_hash=sha('bank.json'))
   t.save(data,'bank.tmp')
   os.replace('bank.tmp','bank-'+str(i%2 if interval==1 else (i//interval)%2)+'.pt')
   del m,data
 if proc.wait()!=0 or i!=end:raise RuntimeError('Short stream')
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]))
