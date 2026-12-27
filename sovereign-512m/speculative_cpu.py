"""Greedy speculative decoding with independent draft/target caches.
Only FP32 target-selected IDs escape. Chunked FP32 arithmetic is subject to numerical parity gates.
"""
import argparse, json, statistics,time
from pathlib import Path
import torch
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from inference_evidence import decode_prompt, pack_dynamic
@torch.inference_mode()
def greedy_speculate(target,draft,ids,*,max_new_tokens,eos,block=4):
 if not 1<=block<=8 or not 1<=max_new_tokens<=64 or not ids or len(ids)+max_new_tokens>target.config.max_seq_len:raise ValueError("bounded context required")
 if target.config.to_dict()!=draft.config.to_dict() or target.training or draft.training:raise ValueError("matching eval architecture required")
 capacity=len(ids)+max_new_tokens;tc=target.new_decode_cache(capacity);dc=draft.new_decode_cache(capacity);x=torch.tensor([ids])
 t=target.forward_cached(x,tc,last_only=True).logits[0,-1];d=draft.forward_cached(x,dc,last_only=True).logits[0,-1]
 result=[];proposed=accepted=verify_calls=0
 while len(result)<max_new_tokens:
  start=tc.length;assert start==dc.length
  proposal=[]
  for _ in range(min(block,max_new_tokens-len(result))):
   token=int(d.argmax());proposal.append(token)
   d=draft.forward_cached(torch.tensor([[token]]),dc,last_only=True).logits[0,-1]
   if token==eos:break
  proposed+=len(proposal);verified=target.forward_cached(torch.tensor([proposal]),tc).logits[0];verify_calls+=1
  for j,token in enumerate(proposal):
   exact=int((t if j==0 else verified[j-1]).argmax())
   if token!=exact:
    # Roll back only logical length; correction overwrites stale positions.
    tc.length=dc.length=start+j
    result.append(exact)
    if exact==eos or len(result)==max_new_tokens:return result,{'proposed':proposed,'accepted':accepted,'target_calls':verify_calls}
    t=target.forward_cached(torch.tensor([[exact]]),tc,last_only=True).logits[0,-1];verify_calls+=1
    d=draft.forward_cached(torch.tensor([[exact]]),dc,last_only=True).logits[0,-1]
    break
   result.append(token);accepted+=1
   if token==eos or len(result)==max_new_tokens:return result,{'proposed':proposed,'accepted':accepted,'target_calls':verify_calls}
  else:t=verified[-1]
 return result,{'proposed':proposed,'accepted':accepted,'target_calls':verify_calls}
@torch.inference_mode()
def run(checkpoint,output,threads):
 torch.set_num_threads(threads);torch.set_num_interop_threads(1)
 digest=_sha256_file(checkpoint);assert digest==checkpoint.with_suffix('.pt.sha256').read_text().strip()
 target,t,meta,_=load_model(checkpoint,'cpu')
 torch.backends.quantized.engine='fbgemm'
 draft,_,_,_=load_model(checkpoint,'cpu');pack_dynamic(draft)
 prompts=['Explain a balance sheet.','¿Qué es una auditoría?','Comment vérifier un résultat?','Was ist ein Backup?','Come funziona un prestito?','Como verificar uma fonte?']
 rows=[]
 for q in prompts:
  ids=decode_prompt(t,q);x=torch.tensor([ids]);start=time.perf_counter()
  ref=target.generate(x,max_new_tokens=16,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=t.eos_id)[0,len(ids):].tolist();ref_s=time.perf_counter()-start;start=time.perf_counter()
  out,c=greedy_speculate(target,draft,ids,max_new_tokens=16,eos=t.eos_id,block=4);sec=time.perf_counter()-start
  row={'prompt':q,'exact_tokens':ref==out,'reference_ids':ref,'speculative_ids':out,'reference_s':ref_s,'speculative_s':sec,'speed_ratio':ref_s/sec,**c};rows.append(row);print(row,flush=True)
 ratio=sum(x['reference_s'] for x in rows)/sum(x['speculative_s'] for x in rows);passed=all(x['exact_tokens'] for x in rows) and ratio>=1.05
 result={'schema':'auro.speculative-cpu.v1','checkpoint_sha256':digest,'model_id':meta['model_id'],'parameters':meta['parameters'],'threads':threads,'block':4,'rows':rows,'speed_ratio':ratio,'accepted_fraction':sum(x['accepted'] for x in rows)/sum(x['proposed'] for x in rows),'passed':passed,'limitations':'Six greedy 16-token probes on one CPU; same-checkpoint dynamic INT8 draft, FP32 target verification. Chunked numerical arithmetic may differ from serial; do not assert universal output parity. Two model copies increase RAM. No change to trained weights.'}
 output.write_text(json.dumps(result,ensure_ascii=False,indent=2));print('result',passed,ratio,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=6);a=p.parse_args();run(a.checkpoint,a.output,a.threads)
