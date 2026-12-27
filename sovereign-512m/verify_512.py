"""Independent exact-reload quality, generation, and optional kernel gate."""
import argparse,gc,json,time,statistics,math
from pathlib import Path
import torch,numpy as np
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from auro_foundry.cpu_kernels import optimize_cpu
from continual_512 import evaluate,examples,ROOT,SYSTEM,LANGS

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=6);a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 m,t,meta,_=load_model(a.checkpoint,'cpu');quality=evaluate(m,t,examples(t));print('QUALITY',json.dumps(quality),flush=True)
 questions=['How can I check a financial report?','¿Qué es una auditoría?','Comment vérifier un résultat?','Was ist eine Sicherung?','Come verifico un pagamento?','Como verificar uma fonte?'];prompts=[[t.bos_id,t.control_id('<system>'),*t.encode(SYSTEM),t.control_id('<user>'),*t.encode(q),t.control_id('<assistant>')] for q in questions]
 samples=[]
 with torch.inference_mode():
  ans=m.generate_many_greedy(prompts,max_new_tokens=24,eos_token_id=t.eos_id,pad_token_id=t.pad_id,max_batch_size=3,max_batch_cache_bytes=64*1024*1024)
  for l,q,s in zip(LANGS,questions,ans):samples.append({'language':l,'prompt':q,'raw_answer':t.decode(s),'tokens':len(s)})
 print('SAMPLES',json.dumps(samples,ensure_ascii=False),flush=True)
 val=np.memmap(ROOT/'data/replay/dataset/validation.bin',dtype='<u4',mode='r');z=torch.tensor(np.stack([np.array(val[i:i+49],dtype=np.int64) for i in (0,4096,8192,12288)]));x,y=z[:,:-1],z[:,1:];results=[];ref=None
 for mode in ('reference','fused-fp32','fused-bf16'):
  if mode!='reference':
   del m;gc.collect();m,_,_,_=load_model(a.checkpoint,'cpu');optimize_cpu(m,mode)
  with torch.inference_mode():
   logits=m(x).logits.float();nll=float(torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1)))
   if ref is None:ref=logits.clone()
   cache=m.new_decode_cache(x.shape[1]);cache_logits=torch.cat([m.forward_cached(x[:,i:i+16],cache).logits.float() for i in (0,16,32)],1);times=[]
   for _ in range(3):
    start=time.monotonic();m.generate(torch.tensor([prompts[0]]),max_new_tokens=12,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=None);times.append(time.monotonic()-start)
   row={'mode':mode,'nll':nll,'max_logit_delta':float((logits-ref).abs().max()),'top1_agreement':float((logits.argmax(-1)==ref.argmax(-1)).float().mean()),'cache_delta':float((cache_logits-logits).abs().max()),'tokens_per_second':12/statistics.median(times),'weight_bytes':sum(p.numel()*p.element_size() for p in m.parameters())};row['speed_ratio']=row['tokens_per_second']/(results[0]['tokens_per_second'] if results else row['tokens_per_second']);row['gate_pass']=mode!='reference' and row['speed_ratio']>=1.05 and row['top1_agreement']>=.99 and nll<=results[0]['nll']+.02 and row['cache_delta']<(.1 if mode=='fused-bf16' else .002);results.append(row);print('KERNEL',json.dumps(row),flush=True)
 a.output.write_text(json.dumps({'schema':'auro.v6.exact-reload','checkpoint_sha256':_sha256_file(a.checkpoint),'model_id':meta['model_id'],'parameters':meta['parameters'],'quality':quality,'raw_samples':samples,'kernel_results':results,'limits':'Small fixed held-out evaluation and 192 positions for kernel parity; not official benchmark or general quality proof. CPU-only same host.'},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
