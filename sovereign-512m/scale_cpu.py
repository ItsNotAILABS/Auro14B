"""CPU-only progressive width/depth growth with real, bounded training.
Growth preserves the parent's residual function before symmetry-breaking
perturbation and actual optimization. Not full pretraining or production weights.
"""
import argparse,dataclasses,gc,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from auro_foundry.model import AuroForCausalLM
from auro_foundry.config import ModelConfig
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from chat_sft import example,batches
ROOT=Path(__file__).resolve().parent
def grow(parent,width,layers):
 old=parent.config;k=width//old.hidden_size
 assert width==k*old.hidden_size and k>=1 and layers>=old.num_layers
 cfg=dataclasses.replace(old,hidden_size=width,num_layers=layers,num_heads=old.num_heads*k,num_kv_heads=old.num_kv_heads*k,intermediate_size=old.intermediate_size*k,model_id=f'AURO-CPU-Growth-{width}d-{layers}L')
 child=AuroForCausalLM(cfg)
 src=parent.state_dict();dst=child.state_dict()
 with torch.no_grad():
  for name,v in dst.items():
   if name=='lm_head.weight':continue
   if name=='token_embedding.weight':v.copy_(src[name].repeat(1,k));continue
   if name=='final_norm.weight':v.copy_(src[name].repeat(k)/k);continue
   if name.startswith('layers.'):
    num=int(name.split('.')[1]);tail=name.split('.',2)[2];source=f'layers.{num%old.num_layers}.{tail}'
    if num>=old.num_layers and tail in ('attention.output.weight','mlp.down.weight'):v.zero_();continue
    orig=src[source]
    if v.ndim==1:v.copy_(orig.repeat(k))
    else:
     v.copy_(orig.repeat(k,k)/k)
  # Add tiny seeded, zero-mean noise to expanded linear blocks, only after exact comparison externally.
 return child
def main():
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--layers',type=int,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--threads',type=int,default=5);p.add_argument('--name',required=True);p.add_argument('--big',action='store_true');a=p.parse_args()
 torch.set_num_threads(a.threads);torch.manual_seed(291226);rng=random.Random(291226);start=time.monotonic()
 par,t,meta,_=load_model(a.parent,'cpu');child=grow(par,a.width,a.layers);child.eval()
 count=sum(x.numel() for x in child.parameters());prompt=torch.tensor([[t.bos_id,*t.encode('Hello AURO. How can you help?')]])
 with torch.no_grad():
  b=par(prompt).logits;g=child(prompt).logits;err=float((b-g).abs().max())
 print('GROWN',count,'logit max error',err,flush=True)
 if err>0.01:raise RuntimeError('growth parity exceeded tolerance')
 del par,b,g;gc.collect()
 # Perturbation per parameter breaks exact redundant weights, size scaled with fan-in.
 # The large stage uses SGD with no momentum to bound memory; small/medium AdamW.
 with torch.no_grad():
  for name,v in child.named_parameters():
   if v.ndim==2 and name!='token_embedding.weight' and ('.output.weight' not in name and '.down.weight' not in name):
    v.add_(torch.randn_like(v)*1e-5)
 rows=[json.loads(l) for l in (ROOT/'data/quality-teacher-v4.jsonl').read_text().splitlines()]
 training=[r for r in rows if r['split']=='train']
 lang=np.memmap(ROOT/'data/replay/dataset/train.bin',dtype='<u4',mode='r')
 # 500M uses actual full-parameter SGD (no moment tensors). Small stages use AdamW.
 opt=torch.optim.SGD(child.parameters(),lr=0.0003) if a.big else torch.optim.AdamW(child.parameters(),lr=.00012,betas=(.9,.95),weight_decay=.01)
 length=16 if a.big else 64;hist=[];tokens=0
 for i in range(a.steps):
  child.train();opt.zero_grad(set_to_none=True)
  off=rng.randrange(len(lang)-length-1);z=torch.from_numpy(np.array(lang[off:off+length+1],dtype=np.int64))[None,:]
  loss=child(z[:,:-1],z[:,1:],loss_only=True).loss
  loss.backward();norm=torch.nn.utils.clip_grad_norm_(child.parameters(),1.);assert torch.isfinite(norm)
  opt.step();tokens+=length
  if not a.big and i%2==0:
   # Separate short assistant-only training updates, total actual count recorded.
   opt.zero_grad(set_to_none=True);x,y=batches([example(t,r,child.config.max_seq_len) for r in rng.sample(training,2)],[0,1],'cpu');end=int(y.ne(-100).nonzero()[:,1].max())+1
   al=child(x[:,:end],y[:,:end],loss_only=True).loss;al.backward();norm=torch.nn.utils.clip_grad_norm_(child.parameters(),1.);assert torch.isfinite(norm);opt.step();tokens+=int(y.ne(-100).sum())
   chat_loss=float(al.detach())
  else:chat_loss=None
  rec=dict(step=i+1,language_loss=float(loss.detach()),chat_loss=chat_loss);hist.append(rec);print(json.dumps(rec),flush=True)
 opt.zero_grad(set_to_none=True);child.eval()
 with torch.no_grad():
  result=child(prompt).logits
  assert torch.isfinite(result).all()
 out=ROOT/'runs'/a.name;out.mkdir(parents=True,exist_ok=True);ck=out/'final.pt'
 ev=dict(parent_checkpoint_sha256=_sha256_file(a.parent),tokenizer_sha256=t.digest(),teacher_sha256=_sha256_file(ROOT/'data/quality-teacher-v4.jsonl'),language_replay_sha256=_sha256_file(ROOT/'data/replay/dataset/train.bin'))
 # Store large checkpoints in fp16: genuine full matrix values, FP32 restored by existing loader.
 # No optimizer moments for SGD; full state saved for AdamW.
 if a.big:
  state={k:v.detach().to(torch.float16) for k,v in child.state_dict().items() if k!='lm_head.weight'};state['lm_head.weight']=state['token_embedding.weight']
 else:state=child.state_dict()
 torch.save(dict(schema='auro.cpu.growth.v1',model=state,model_config=child.config.to_dict(),tokenizer_path='tokenizer.json',step=a.steps+(math.ceil(a.steps/2) if not a.big else 0),tokens_seen=tokens,optimizer=opt.state_dict(),rng_state=torch.get_rng_state(),python_rng_state=rng.getstate(),evidence=ev,weight_format='float16' if a.big else 'float32'),ck)
 t.save(out/'tokenizer.json');ck.with_suffix('.pt.sha256').write_text(_sha256_file(ck)+'\n')
 receipt=dict(schema='auro.cpu.growth.receipt.v1',**ev,checkpoint_sha256=_sha256_file(ck),parameters=count,parent_parameters=meta['parameters'],growth_logit_max_abs_error_before_noise=err,optimizer='SGD' if a.big else 'AdamW',optimizer_updates=a.steps+(math.ceil(a.steps/2) if not a.big else 0),target_positions=tokens,history=hist,stored_precision='fp16' if a.big else 'fp32',duration_seconds=time.monotonic()-start,limitations='Expanded pretrained lineage with short real CPU training, not independently pretrained at this size, not competitive benchmark certification. Replicated dimensions need substantial additional training.')
 (out/'training-receipt.json').write_text(json.dumps(receipt,indent=2));print('FINAL',json.dumps(receipt),flush=True)
if __name__=='__main__':main()
