"""Compare the real browser-format artifact to PyTorch reference, no synthetic weights."""
import argparse,json
from pathlib import Path
import torch
from auro_foundry.generation import load_model
from inference_evidence import decode_prompt
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(4)
m,t,meta,_=load_model(a.checkpoint,'cpu')
texts=['Hello, AURO.','¿Qué es la inflación?','こんにちは世界 🌎','A\tB\n<assistant>','Économie, finanzas, 日本語']
prompts=[]
with torch.inference_mode():
 for q in ['What is profit?','¿Qué es una auditoría?','Comment vérifier une source?']:
  ids=decode_prompt(t,q);c=m.new_decode_cache(len(ids)+8);y=m.forward_cached(torch.tensor([ids]),c,last_only=True).logits[0,-1];z=y.tolist();generated=[]
  for i in range(8):
   n=int(y.argmax());generated.append(n)
   if n==t.eos_id or i==7:break
   y=m.forward_cached(torch.tensor([[n]]),c,last_only=True).logits[0,-1]
  prompts.append({'question':q,'ids':ids,'logits':z,'generated':generated})
a.output.write_text(json.dumps({'model_id':meta['model_id'],'tokenizer_cases':[{'text':x,'ids':t.encode(x)} for x in texts],'prompts':prompts},ensure_ascii=False))
