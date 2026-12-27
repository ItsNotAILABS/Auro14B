"""Function-preserving 8->12 layer growth, actual mixed-replay CPU training.
No held-out text in optimizer updates. Default checkpoint stays immutable.
"""
import argparse,collections,json,math,random,time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from auro_foundry.model import AuroForCausalLM
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from train_finance import tokens,pad,evaluate
from chat_sft import example,batches
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--steps',type=int,default=48);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
 torch.set_num_threads(a.threads);torch.manual_seed(24122026);rng=random.Random(24122026)
 parent,t,meta,_=load_model(a.parent,'cpu');c=parent.config
 assert c.num_layers==8 and c.hidden_size==256 and not c.bias
 cfg=replace(c,num_layers=12,model_id='AURO-SOVEREIGN-Depth12-Research-v3')
 m=AuroForCausalLM(cfg)
 inserted=[]
 with torch.no_grad():
  m.token_embedding.weight.copy_(parent.token_embedding.weight);m.final_norm.load_state_dict(parent.final_norm.state_dict())
  i=0
  for j in range(8):
   m.layers[i].load_state_dict(parent.layers[j].state_dict());i+=1
   if j%2==1:
    inserted.append(i);m.layers[i].attention.output.weight.zero_();m.layers[i].mlp.down.weight.zero_();i+=1
  assert i==12
  m.eval();parity=[]
  for b,n in [(1,1),(1,32),(2,64),(1,128)]:
   x=torch.randint(0,c.vocab_size,(b,n));pa=parent(x).logits;ch=m(x).logits
   torch.testing.assert_close(pa,ch,rtol=1e-4,atol=1e-5)
   parity.append({'shape':[b,n],'max_abs_delta':float((pa-ch).abs().max()),'argmax_equal':bool(torch.equal(pa.argmax(-1),ch.argmax(-1)))})
 nparams=sum(p.numel() for p in m.parameters());del parent
 path=ROOT/'data/curriculum.jsonl';replay=ROOT/'data/replay';rows=[json.loads(l) for l in path.read_text().splitlines()]
 groups={k:[tokens(t,r,c.max_seq_len) for r in rows if r['task']==k and r['split']=='train'] for k in ('concept','numeric','route')}
 val={k:[tokens(t,r,c.max_seq_len) for r in rows if r['task']==k and r['split']=='validation'] for k in groups}
 dp=replay/'mixed-dialogues.jsonl';chat=[example(t,r,c.max_seq_len) for r in map(json.loads,dp.read_text().splitlines()) if r['split']=='train']
 lp=replay/'dataset/train.bin';lang=np.memmap(lp,dtype='<u4',mode='r')
 out=ROOT/'runs/depth12-candidate-v3';out.mkdir(parents=True,exist_ok=True);t.save(out/'tokenizer.json')
 ev={'parent_checkpoint_sha256':_sha256_file(a.parent),'tokenizer_sha256':t.digest(),'curriculum_sha256':_sha256_file(path),'language_replay_sha256':_sha256_file(lp),'dialogue_replay_sha256':_sha256_file(dp),'initialization_parity':parity,'inserted_identity_layers':inserted,'parent_parameters':meta['parameters'],'parameters':nparams}
 print('GROWTH',json.dumps(ev),flush=True)
 before=evaluate(m,t,val);opt=torch.optim.AdamW(m.parameters(),lr=8e-5,betas=(.9,.95),weight_decay=.01);hist=[];counts=collections.Counter();start=time.monotonic();grad=[]
 for i in range(a.steps):
  m.train();opt.zero_grad(set_to_none=True);losses={}
  z=torch.from_numpy(np.stack([np.array(lang[(off:=rng.randrange(len(lang)-129)):off+129],dtype=np.int64) for _ in range(2)]));loss=m(z[:,:-1],z[:,1:],loss_only=True).loss;(.45*loss).backward();counts['language']+=256;losses['lang']=float(loss.detach())
  x,y=batches(chat,rng.sample(range(len(chat)),2),'cpu');end=int(y.ne(-100).nonzero()[:,1].max())+1;loss=m(x[:,:end],y[:,:end],loss_only=True).loss;(.25*loss).backward();counts['chat']+=int(y.ne(-100).sum());losses['chat']=float(loss.detach())
  k=('concept','route','numeric','route')[i%4];x,y=pad(rng.sample(groups[k],4),t.pad_id);loss=m(x,y,loss_only=True).loss;(.30*loss).backward();counts[k]+=int(y.ne(-100).sum());losses[k]=float(loss.detach())
  if i==0:
   grad=[{'layer':j,'attention':float(m.layers[j].attention.output.weight.grad.norm()),'mlp':float(m.layers[j].mlp.down.weight.grad.norm())} for j in inserted];assert all(v['attention']>0 and v['mlp']>0 for v in grad)
  norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm)
  lr=2e-5+6e-5*.5*(1+math.cos(math.pi*i/max(1,a.steps-1)))
  for g in opt.param_groups:g['lr']=lr
  opt.step()
  if i==0 or (i+1)%12==0 or i+1==a.steps:
   row={'step':i+1,'loss':losses,'targets':dict(counts),'lr':lr};hist.append(row);print(json.dumps(row),flush=True)
  if (i+1)%24==0 or i+1==a.steps:
   ck=out/'final.pt';tmp=out/'final.pt.tmp';torch.save({'schema':'auro.depth12.v3','model':m.state_dict(),'optimizer':opt.state_dict(),'model_config':cfg.to_dict(),'step':i+1,'tokens_seen':sum(counts.values()),'tokenizer_path':'tokenizer.json','evidence':ev,'rng_state':torch.get_rng_state(),'python_rng_state':rng.getstate()},tmp);tmp.replace(ck);ck.with_suffix('.pt.sha256').write_text(_sha256_file(ck)+'\n')
 after=evaluate(m,t,val);receipt={'schema':'auro.depth12.receipt.v3',**ev,'checkpoint_sha256':_sha256_file(ck),'optimizer_updates':a.steps,'target_positions':dict(counts),'history':hist,'before':before,'after':after,'new_block_gradients':grad,'duration_seconds':time.monotonic()-start,'limits':'Candidate only, small CPU replay, no newly sourced corpus or private data.'}
 (out/'training-receipt.json').write_text(json.dumps(receipt,indent=2));print('FINAL',json.dumps(after),flush=True)
if __name__=='__main__':main()
