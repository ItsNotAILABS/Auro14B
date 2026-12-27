"""Exact-checkpoint, disclosed original diagnostic; never a standard benchmark."""
import argparse,hashlib,json,math,platform,time,statistics,gc
from pathlib import Path
import torch
from torch import nn
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file

SYSTEM="You are AURO, a helpful local assistant. Reply in the user's language. Explain clearly and verify claims. Do not invent access or actions."
# Independently authored fixed diagnostic; not used to tune weights or choose models.
# Four choices with balanced correct positions. Exact single-label forced-choice, not free response.
FIN=[
("Revenue 125 and expenses 80. Profit?",["45","205","80","125"],0),
("Buy at 80 and sell at 100 without fees. Return?",["20%","25%","80%","125%"],1),
("1000 at 5% simple annual interest for two years. End value?",["1050","1105","1100","1000"],2),
("Assets 900, liabilities 350. Equity?",["1250","350","900","550"],3),
("Cash flow 110 and capital expenditure 40. Free cash flow?",["70","150","110","40"],0),
("A stock costs 50 and earns 5 per share. P/E?",["5","10","50","250"],1),
("A portfolio drops from 200 to 150. Drawdown?",["33.3%","50%","25%","75%"],2),
("A bond price rises with fixed cash flows. Yield generally?",["rises","stays constant","doubles","falls"],3),
("Nominal return 10%, inflation 0%. Real return?",["10%","0%","100%","-10%"],0),
("Two equally weighted assets return 4% and 8%. Portfolio return?",["12%","6%","4%","8%"],1),
("A 100 principal earns 10% compounded twice. Value?",["120","110","121","100"],2),
("Market capitalization: 10 million shares at 3 dollars?",["3 million","10 million","13 million","30 million"],3)
]
LANG=[
("en","Mira put the key inside a blue box. Where is the key?",["blue box","desk","pocket","shelf"],0),
("en","Sam arrived before Lee. Who arrived first?",["Lee","Sam","both","neither"],1),
("es","Ana guardó el libro debajo de la mesa. ¿Dónde está?",["en la silla","en la bolsa","debajo de la mesa","en la ventana"],2),
("es","Luis tiene dos lápices y recibe uno más. ¿Cuántos tiene?",["uno","dos","cuatro","tres"],3),
("fr","Paul porte un manteau rouge. De quelle couleur est-il?",["rouge","bleu","vert","noir"],0),
("fr","Marie est arrivée mardi, Jean mercredi. Qui est arrivé en premier?",["Jean","Marie","les deux","personne"],1),
("de","Das Brot liegt im Schrank. Wo liegt es?",["auf dem Tisch","im Auto","im Schrank","im Garten"],2),
("de","Nina hat vier Münzen und gibt eine weg. Wie viele bleiben?",["eins","zwei","vier","drei"],3),
("it","Il treno parte alle otto. Quando parte?",["alle otto","alle nove","alle sette","a mezzogiorno"],0),
("it","Marco ha una penna; Carla ne ha due. Chi ne ha di più?",["Marco","Carla","nessuno","uguali"],1),
("pt","O gato está atrás da porta. Onde está?",["na janela","na cama","atrás da porta","na rua"],2),
("pt","Rui tem cinco maçãs e come duas. Quantas restam?",["duas","cinco","quatro","três"],3)
]
def sha(x):return hashlib.sha256(x).hexdigest()
def decode_prompt(t,q):
 return [t.bos_id,t.control_id('<system>'),*t.encode(SYSTEM),t.control_id('<user>'),*t.encode(q),t.control_id('<assistant>')]
def dataset(t):
 out=[]
 for lang,q,opts,i in [('finance',*r) for r in FIN]+LANG:
  p=q+'\n'+' '.join(f'{a}. {b}' for a,b in zip('ABCD',opts))+'\nChoose A, B, C or D.'
  out.append((lang,p,i,decode_prompt(t,p)))
 return out
def labels(t):
 ids=[t.encode(x) for x in 'ABCD'];assert all(len(x)==1 for x in ids);return [x[0] for x in ids]
@torch.inference_mode()
def test(m,t,rows):
 lab=labels(t);out=[];nll=[];logits=[]
 for lang,p,expected,ids in rows:
  x=torch.tensor([ids]);y=m(x).logits[0,-1].float();sc=y[lab];guess=int(sc.argmax());nll.append(float(-sc.log_softmax(0)[expected]));logits.append(y)
  out.append({'group':lang,'prompt':p,'expected':'ABCD'[expected],'predicted':'ABCD'[guess],'correct':guess==expected})
 groups={}
 for g in ['finance','multilingual']:
  z=[x for x in out if (x['group']=='finance')==(g=='finance')];groups[g]={'correct':sum(x['correct'] for x in z),'total':len(z)}
 return {'scores':groups,'choice_nll':statistics.mean(nll),'responses':out},torch.stack(logits)
@torch.inference_mode()
def latency(m,t):
 prompt=decode_prompt(t,'Explain what a balance sheet is.');trials=[]
 for _ in range(3):
  c=m.new_decode_cache(len(prompt)+12);tick=time.perf_counter();y=m.forward_cached(torch.tensor([prompt]),c,last_only=True).logits[0,-1];first=time.perf_counter()-tick;next_id=int(y.argmax());start=time.perf_counter()
  for _ in range(11):
   y=m.forward_cached(torch.tensor([[next_id]]),c,last_only=True).logits[0,-1];next_id=int(y.argmax())
  trials.append({'ttft_seconds':first,'decode_tokens_per_second':11/(time.perf_counter()-start),'prompt_tokens':len(prompt),'cache_bytes':c.allocated_bytes})
 return {'trials':trials,'median_ttft_s':statistics.median(x['ttft_seconds'] for x in trials),'median_decode_tps':statistics.median(x['decode_tokens_per_second'] for x in trials)}
def pack_dynamic(m):
 # Preserve tied output embedding and all norm parameters; quantize transformer linear projections only.
 names={n for n,x in m.named_modules() if isinstance(x,nn.Linear) and n!='lm_head'}
 return torch.ao.quantization.quantize_dynamic(m,names,dtype=torch.qint8,inplace=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 d=_sha256_file(a.checkpoint);assert d==a.checkpoint.with_suffix('.pt.sha256').read_text().strip()
 m,t,meta,_=load_model(a.checkpoint,'cpu');rows=dataset(t);base,ref=test(m,t,rows);perf=latency(m,t);print('reference',meta['model_id'],base['scores'],perf,flush=True)
 engine='fbgemm' if 'fbgemm' in torch.backends.quantized.supported_engines else 'qnnpack';torch.backends.quantized.engine=engine;pack_dynamic(m)
 new,other=test(m,t,rows);fast=latency(m,t)
 agreement=float((ref.argmax(-1)==other.argmax(-1)).float().mean());choice_agreement=sum(x['predicted']==y['predicted'] for x,y in zip(base['responses'],new['responses']))/len(rows)
 ratio=fast['median_decode_tps']/perf['median_decode_tps'];gate=agreement>=.99 and choice_agreement==1 and new['choice_nll']<=base['choice_nll']+.02 and ratio>=1.05
 report={'schema':'auro.inference-evidence.v1','checkpoint_sha256':d,'tokenizer_sha256':t.digest(),'model_id':meta['model_id'],'parameters':meta['parameters'],'diagnostic_sha256':sha(json.dumps([x[:3] for x in rows],ensure_ascii=False).encode()),'threads':a.threads,'hardware':{'processor':platform.processor(),'machine':platform.machine(),'torch':torch.__version__,'cpu':next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),None)},'reference':{**base,'performance':perf},'dynamic_int8':{**new,'performance':fast,'engine':engine,'top1_agreement':agreement,'choice_agreement':choice_agreement,'speed_ratio':ratio,'promote':gate},'limitations':'24 independently authored forced-choice diagnostic prompts; no official benchmark, no free-response quality or investment suitability. 25% chance baseline per question. Latency excludes checkpoint loading and network; single request on host. Quantization in-memory only; original FP16 weights unchanged.'}
 a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2));print('int8',meta['model_id'],new['scores'],fast,'gate',gate,ratio,agreement,choice_agreement,flush=True)
if __name__=='__main__':main()
