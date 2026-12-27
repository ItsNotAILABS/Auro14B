"""Export exact native model weights; test storage, error and held-out continuity."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from auro_foundry.generation import load_model
from auro_foundry.quantized import pack,restore
from auro_foundry.training import _sha256_file
from chat_sft import prefix
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=ROOT/'runs/finance-production-native/final.pt');p.add_argument('--out',type=Path,default=ROOT/'runs/quantized-v4');p.add_argument('--threads',type=int,default=2);a=p.parse_args()
 torch.set_num_threads(a.threads);a.out.mkdir(parents=True,exist_ok=True);m,t,meta,_=load_model(a.checkpoint,'cpu');t.save(a.out/'tokenizer.json')
 common=dict(model_config=m.config.to_dict(),tokenizer_path='tokenizer.json',step=meta['step'],tokens_seen=meta['tokens_seen'],evidence=dict(parent_checkpoint_sha256=_sha256_file(a.checkpoint),tokenizer_sha256=t.digest()))
 paths={}
 for bits in (32,8,4):
  path=a.out/f'weights-{bits}.pt';paths[bits]=path
  payload=dict(**common,schema='auro.inference.v1',weight_format='float32',model=m.state_dict()) if bits==32 else dict(**common,schema='auro.quantized.v1',weight_format=f'int{bits}-packed',quantized=pack(m.state_dict(),bits))
  torch.save(payload,path);path.with_suffix('.pt.sha256').write_text(_sha256_file(path)+'\n')
 validation=ROOT/'data/replay/dataset/val.bin'
 if not validation.exists():validation=ROOT/'data/replay/dataset/validation.bin'
 lang=np.memmap(validation,dtype='<u4',mode='r')
 offsets=np.linspace(0,len(lang)-65,24,dtype=int);z=torch.tensor(np.stack([np.array(lang[o:o+65],dtype=np.int64) for o in offsets]));x,y=z[:,:-1],z[:,1:]
 prompts=['Hello, how are you?','What is cash flow?','Explain market risk.','¿Qué es la inflación?','What should you do without a live price?','What is a payment quote?']
 rows=[];base=None
 with torch.inference_mode():
  for bits,path in paths.items():
   start=time.monotonic();model,_,_,_=load_model(path,'cpu');load_s=time.monotonic()-start
   logits=torch.cat([model(v).logits for v in x.split(4)]);loss=float(torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten()))
   if base is None:base=logits
   outputs=[];start=time.monotonic()
   for q in prompts:
    ids=prefix(t,q);aids=torch.tensor([ids]);o=model.generate(aids,max_new_tokens=24,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=t.eos_id);outputs.append(t.decode(o[0,len(ids):].tolist()))
   row=dict(bits=bits,bytes=path.stat().st_size,sha256=_sha256_file(path),heldout_nll=loss,logit_mae=float((logits-base).abs().mean()),top1_agreement=float((logits.argmax(-1)==base.argmax(-1)).float().mean()),load_seconds=load_s,decode_seconds=time.monotonic()-start,outputs=outputs)
   rows.append(row);print(json.dumps(row),flush=True)
 for row in rows:row['compression_vs_fp32']=rows[0]['bytes']/row['bytes'];row['nll_delta']=row['heldout_nll']-rows[0]['heldout_nll'];row['exact_reply_agreement']=sum(x==y for x,y in zip(row['outputs'],rows[0]['outputs']));row['storage_gate']=abs(row['nll_delta'])<=.03 and row['top1_agreement']>=.95
 receipt=dict(schema='auro.quantization.v4',source_checkpoint_sha256=common['evidence']['parent_checkpoint_sha256'],validation_file_sha256=_sha256_file(validation),heldout_tokens=y.numel(),prompts=prompts,results=rows,limitations='INT8 per-row, INT4 groups of 64, symmetric weights with tied storage deduplication and FP32 small tensors. Restores FP32 for inference. File compression only; no claim of integer speedup or broad quality parity.')
 (a.out/'quantization-receipt.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
