"""Compare native dense linear layers against real CPU dynamic integer kernels."""
import copy,json,time
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.ao.quantization import quantize_dynamic,per_channel_dynamic_qconfig
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from chat_sft import prefix
ROOT=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(2);path=ROOT/'runs/finance-production-native/final.pt';m,t,_,_=load_model(path,'cpu')
 engine='fbgemm' if 'fbgemm' in torch.backends.quantized.supported_engines else 'x86'
 torch.backends.quantized.engine=engine
 names={n:per_channel_dynamic_qconfig for n,v in m.named_modules() if isinstance(v,nn.Linear) and n!='lm_head'}
 q=quantize_dynamic(copy.deepcopy(m),qconfig_spec=names,inplace=True)
 count=sum(isinstance(v,torch.ao.nn.quantized.dynamic.Linear) for v in q.modules())
 val=ROOT/'data/replay/dataset/validation.bin';arr=np.memmap(val,dtype='<u4',mode='r');z=torch.tensor(np.stack([np.array(arr[i:i+65],dtype=np.int64) for i in np.linspace(0,len(arr)-65,24,dtype=int)]));x,y=z[:,:-1],z[:,1:]
 prompts=['Hello, how are you?','What is cash flow?','Explain market risk.','¿Qué es la inflación?','What should you do without a live price?','What is a payment quote?']
 results=[];base=None
 with torch.inference_mode():
  for name,model in [('fp32',m),('dynamic_int8',q)]:
   logits=torch.cat([model(v).logits for v in x.split(4)]);loss=float(torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten()))
   if base is None:base=logits
   durations=[];outputs=[]
   for run in range(4):
    st=time.monotonic();output=[]
    for prompt in prompts:
     ids=prefix(t,prompt);o=model.generate(torch.tensor([ids]),max_new_tokens=24,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=t.eos_id);output.append(t.decode(o[0,len(ids):].tolist()))
    if run:durations.append(time.monotonic()-st)
    outputs=output
   results.append(dict(mode=name,nll=loss,top1_agreement=float((logits.argmax(-1)==base.argmax(-1)).float().mean()),median_seconds=float(np.median(durations)),outputs=outputs))
   print(results[-1],flush=True)
 receipt=dict(schema='auro.dynamic_int8.kernel.v4',checkpoint_sha256=_sha256_file(path),cpu_backend=engine,quantized_linear_layers=count,heldout_tokens=y.numel(),results=results,limitations='Real CPU dynamic INT8 linear kernels; embedding and tied head are FP32, not total integer model. Single hardware configuration, six short greedy requests, no production speed guarantee.')
 receipt['dynamic_decode_speed_ratio']=results[0]['median_seconds']/results[1]['median_seconds'];receipt['promotion']=results[1]['top1_agreement']>=.95 and results[1]['nll']-results[0]['nll']<=.03 and receipt['dynamic_decode_speed_ratio']>=1.05
 (ROOT/'evidence/v4-integer-runtime.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
