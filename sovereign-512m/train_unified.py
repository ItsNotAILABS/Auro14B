"""Bounded continuation of the actual finance checkpoint. No validation rows used for updates."""
import argparse, collections, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from train_finance import tokens,pad,evaluate
from chat_sft import example,batches
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--steps',type=int,default=90);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
 torch.set_num_threads(a.threads);torch.manual_seed(12232026);rng=random.Random(12232026)
 m,t,meta,_=load_model(a.parent,'cpu'); path=ROOT/'data/curriculum.jsonl'; replay=ROOT/'data/replay'; rows=[json.loads(l) for l in path.read_text().splitlines()]
 groups={k:[tokens(t,r,m.config.max_seq_len) for r in rows if r['task']==k and r['split']=='train'] for k in ('concept','numeric','route')}
 val={k:[tokens(t,r,m.config.max_seq_len) for r in rows if r['task']==k and r['split']=='validation'] for k in groups}
 dp=replay/'mixed-dialogues.jsonl'; chat=[example(t,r,m.config.max_seq_len) for r in map(json.loads,dp.read_text().splitlines()) if r['split']=='train']
 lp=replay/'dataset/train.bin'; lang=np.memmap(lp,dtype='<u4',mode='r'); out=ROOT/'runs/unified-replay-v2';out.mkdir(parents=True,exist_ok=True)
 before=evaluate(m,t,val);print('BASE',json.dumps(before),flush=True)
 opt=torch.optim.AdamW(m.parameters(),lr=0.00012,betas=(.9,.95),weight_decay=.01);counts=collections.Counter();hist=[];start=time.monotonic()
 for i in range(a.steps):
  m.train();opt.zero_grad(set_to_none=True); losses={}
  # 60% broad language replay; 20% chat; 20% specialist (balanced rotating).
  arr=np.stack([np.array(lang[(off:=rng.randrange(len(lang)-129)):off+129],dtype=np.int64) for _ in range(3)])
  z=torch.from_numpy(arr);loss=m(z[:,:-1],z[:,1:],loss_only=True).loss;(.60*loss).backward();counts['language']+=384;losses['language']=float(loss.detach())
  x,y=batches(chat,rng.sample(range(len(chat)),2),'cpu');end=int(y.ne(-100).nonzero()[:,1].max())+1
  loss=m(x[:,:end],y[:,:end],loss_only=True).loss;(.20*loss).backward();counts['chat']+=int(y.ne(-100).sum());losses['chat']=float(loss.detach())
  k=('route','concept','route','numeric')[i%4];x,y=pad(rng.sample(groups[k],6),t.pad_id);loss=m(x,y,loss_only=True).loss;(.20*loss).backward();counts[k]+=int(y.ne(-100).sum());losses[k]=float(loss.detach())
  norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm);lr=.000025+.000095*.5*(1+math.cos(math.pi*i/max(1,a.steps-1)))
  for g in opt.param_groups:g['lr']=lr
  opt.step()
  if i==0 or (i+1)%15==0 or i+1==a.steps:
   row={'step':i+1,'loss':losses,'targets':dict(counts),'lr':lr};hist.append(row);print(json.dumps(row),flush=True)
  if (i+1)%30==0 or i+1==a.steps:
   ck=out/'final.pt';tmp=out/'final.pt.tmp';cfg=m.config.to_dict();cfg['model_id']='AURO-SOVEREIGN-6.7M-Unified-Replay-v2'
   ev={'parent_checkpoint_sha256':_sha256_file(a.parent),'tokenizer_sha256':t.digest(),'curriculum_sha256':_sha256_file(path),'language_replay_sha256':_sha256_file(lp),'dialogue_replay_sha256':_sha256_file(dp)}
   torch.save({'schema':'auro.unified.replay.v2','model':m.state_dict(),'optimizer':opt.state_dict(),'model_config':cfg,'tokenizer_path':'tokenizer.json','step':i+1,'tokens_seen':sum(counts.values()),'evidence':ev,'rng_state':torch.get_rng_state(),'python_rng_state':rng.getstate()},tmp);tmp.replace(ck);t.save(out/'tokenizer.json');ck.with_suffix('.pt.sha256').write_text(_sha256_file(ck)+'\n')
 after=evaluate(m,t,val);receipt={'schema':'auro.unified.replay.receipt.v2',**ev,'checkpoint_sha256':_sha256_file(ck),'optimizer_updates':a.steps,'parameters':meta['parameters'],'target_positions':dict(counts),'history':hist,'before':before,'after':after,'duration_seconds':time.monotonic()-start,'limits':'Rehearsal of existing train split only; no new private user data or general-intelligence certification. Optimizer reset for objective change.'}
 (out/'training-receipt.json').write_text(json.dumps(receipt,indent=2));print('FINAL',json.dumps(after),flush=True)
if __name__=='__main__':main()
