"""Export genuine trained-growth weights; verify reload and an actual native chat."""
import argparse,json,time,gc
from pathlib import Path
import torch
from auro_foundry.quantized import pack
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from chat_sft import prefix
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--threads',type=int,default=5);p.add_argument('--bits',type=int,default=8);a=p.parse_args()
 torch.set_num_threads(a.threads)
 src=ROOT/'runs'/a.run/'final.pt';out=ROOT/'runs'/(a.run+'-export');out.mkdir(exist_ok=True)
 payload=torch.load(src,map_location='cpu',weights_only=True)
 from auro_foundry.tokenizer import AuroBPETokenizer
 t=AuroBPETokenizer.load(src.parent/'tokenizer.json');t.save(out/'tokenizer.json')
 dst=out/f'weights-{a.bits}.pt'
 ev={'parent_checkpoint_sha256':_sha256_file(src),'tokenizer_sha256':t.digest()}
 packed=pack(payload['model'],a.bits);config=payload['model_config'];step=payload['step'];seen=payload['tokens_seen']
 torch.save(dict(schema='auro.quantized.v1',quantized=packed,model_config=config,tokenizer_path='tokenizer.json',step=step,tokens_seen=seen,evidence=ev,weight_format=f'int{a.bits}-packed'),dst)
 dst.with_suffix('.pt.sha256').write_text(_sha256_file(dst)+'\n');del payload,packed;gc.collect()
 start=time.monotonic();m,t,meta,_=load_model(dst,'cpu');load_sec=time.monotonic()-start
 samples=[]
 with torch.inference_mode():
  for prompt in ('Explain revenue and profit.','Hello AURO, how can you help?','What is a quote?'):
   ids=prefix(t,prompt);start=time.monotonic();g=m.generate(torch.tensor([ids]),max_new_tokens=24,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=t.eos_id);samples.append(dict(prompt=prompt,answer=t.decode(g[0,len(ids):].tolist()),generated_tokens=g.shape[1]-len(ids),seconds=time.monotonic()-start))
 receipt=dict(schema='auro.growth.export.v1',**ev,checkpoint_sha256=_sha256_file(dst),parameters=meta['parameters'],source_file_bytes=src.stat().st_size,packed_file_bytes=dst.stat().st_size,load_seconds=load_sec,weight_format=meta['weight_format'],execution_precision=meta['execution_precision'],samples=samples,limitations='Native CPU reload and generation; no broad quality certification. Storage compression; FP32 runtime restoration. Growth checkpoint is not a fully pretrained model.')
 (out/'export-receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2),flush=True)
if __name__=='__main__':main()
