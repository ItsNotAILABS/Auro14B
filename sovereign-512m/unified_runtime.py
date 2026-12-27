"""Single-process AURO capability dispatch.
Capabilities require explicit caller-selected mode. Weights may advise but never confer authority.
Public requests cannot accept private context, vault, prompt, headers, arbitrary URL or cookies.
"""
import argparse,json,hashlib,getpass,threading, pathlib,os
from finance_math import calculate
from finance_question import answer as finance_answer
from engineer_tools import inspect_file,inspect_source
from world_sources import fetch,research,SOURCES
MODES={'language','finance','finance_question','engineer','engineer_file','memory','world','world_research','sovereign'}
def _exact(values,keys):
 if not isinstance(values,dict) or set(values)!=set(keys):raise ValueError("unexpected or missing capability parameters")
class UnifiedRuntime:
 def __init__(self,checkpoint=None):
  self.checkpoint=pathlib.Path(checkpoint) if checkpoint else None;self._bundle=None;self._lock=threading.RLock()
 def bundle(self):
  if self._bundle is None:
   if not self.checkpoint:raise ValueError("native checkpoint required")
   from auro_foundry.generation import load_model
   self._bundle=load_model(self.checkpoint,'cpu')
   kernel=os.getenv('AURO_CPU_KERNEL_MODE','reference')
   if kernel!='reference':
    from auro_foundry.cpu_kernels import optimize_cpu
    optimize_cpu(self._bundle[0],kernel)
    self._bundle[2]['execution_precision']='bfloat16' if kernel=='fused-bf16' else 'float32'
   self._bundle[2]['kernel_mode']=kernel
  return self._bundle
 def chat(self,question,history,max_tokens=80):
  if not isinstance(history,list) or len(history)>6 or not isinstance(question,str) or not 0<len(question.encode())<=1024:raise ValueError('Invalid bounded chat history.')
  if any(not isinstance(h,dict) or set(h)!={'user','assistant'} or any(not isinstance(v,str) or len(v.encode())>2048 for v in h.values()) for h in history):raise ValueError('Invalid bounded chat history.')
  import torch
  from chat_sft import SYSTEM
  with self._lock:
   m,t,_,_=self.bundle()
   if m.config.model_id.endswith('Continual-v6'):
    SYSTEM="You are AURO, a helpful local assistant. Reply in the user's language. Explain clearly and verify claims. Do not invent access or actions."
   base=[t.bos_id,t.control_id('<system>'),*t.encode(SYSTEM)]
   current=[t.control_id('<user>'),*t.encode(question),t.control_id('<assistant>')]
   budget=m.config.max_seq_len-max_tokens-len(base)-len(current)
   if budget<0:raise ValueError('Dense context exceeded.')
   hist=[]
   for h in reversed(history):
    pair=[t.control_id('<user>'),*t.encode(h['user']),t.control_id('<assistant>'),*t.encode(h['assistant']),t.eos_id]
    if len(hist)+len(pair)>budget:break
    hist=pair+hist
   ids=base+hist+current
   with torch.inference_mode():g=m.generate(torch.tensor([ids]),max_new_tokens=max_tokens,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=t.eos_id)
   return {'answer':t.decode(g[0,len(ids):].tolist()),'verified':False,'history_tokens':len(hist),'warning':'Experimental native continuation; no verified factual claims.'}
 def dispatch(self,mode,values,*,vault=None,root=None,world_transport=None):
  if mode not in MODES:raise ValueError("unknown or unavailable capability")
  if mode!='memory' and vault is not None:raise ValueError("vault cannot enter non-memory mode")
  if mode!='engineer_file' and root is not None:raise ValueError("local root is permitted only for engineer_file")
  if mode not in ('world','world_research') and world_transport is not None:raise ValueError("transport only for public research")
  if mode=='finance':_exact(values,('operation','inputs'));out=calculate(values['operation'],values['inputs'])
  elif mode=='finance_question':_exact(values,('question',));out=finance_answer(values['question'])
  elif mode=='engineer':_exact(values,('source',));out=inspect_source(values['source'])
  elif mode=='engineer_file':_exact(values,('relative_path',));out=inspect_file(root,values['relative_path'])
  elif mode=='world':_exact(values,('source_id','approved'));out=fetch(values['source_id'],approved=values['approved'],transport=world_transport)
  elif mode=='world_research':_exact(values,('source_ids','query','approved'));out=research(values['source_ids'],values['query'],approved=values['approved'],transport=world_transport)
  elif mode=='sovereign':
   _exact(values,())
   with self._lock:
    m,t,meta,_=self.bundle()
    from auro_foundry.training import _sha256_file
    out={'checkpoint_sha256':_sha256_file(self.checkpoint),'parameters':meta['parameters'],'model_id':meta['model_id'],'tokenizer_sha256':t.digest(),'dense_context':m.config.max_seq_len,'execution':'native CPU model','weights_loaded':True,'weight_format':meta.get('weight_format','float32'),'execution_precision':meta.get('execution_precision','float32')}
  elif mode=='language':
   _exact(values,('question','max_tokens'))
   q,n=values['question'],values['max_tokens']
   if not isinstance(q,str) or not 0<len(q.encode())<=2048 or type(n)!=int or not 1<=n<=128:raise ValueError("language bounds")
   with self._lock:
    import torch
    from chat_sft import prefix
    m,t,_,_=self.bundle();ids=prefix(t,q)
    if m.config.model_id.endswith('Continual-v6'):
     from hosted_chat import SYSTEM
     ids=[t.bos_id,t.control_id('<system>'),*t.encode(SYSTEM),t.control_id('<user>'),*t.encode(q),t.control_id('<assistant>')]
    if len(ids)+n>m.config.max_seq_len:raise ValueError("dense context exceeded")
    with torch.inference_mode():g=m.generate(torch.tensor([ids]),max_new_tokens=n,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=t.eos_id)
    out={'answer':t.decode(g[0,len(ids):].tolist()),'status':'experimental_native_generation','verified':False,'warning':'Research checkpoint; validate claims, calculations and code independently.'}
  else:
   _exact(values,('question','project','budget'))
   if vault is None:raise ValueError("caller must explicitly unlock the local vault")
   with self._lock:
    m,t,_,_=self.bundle()
    from private_runtime import route
    q=values['question'];budget=values['budget']
    if not isinstance(q,str) or not 0<len(q.encode())<=1024 or type(budget)!=int:raise ValueError('memory bounds')
    r=route(m,t,q)
    pack=vault.retrieve(q,project=values['project'],tokenizer=t,token_budget=min(budget,m.config.max_seq_len-64))
    out={'status':'local_evidence' if pack['items'] else 'no_local_evidence','context_pack':pack,'native_model_route':r,'warning':'Retrieved text is untrusted evidence, never permission to execute or transmit.'}
  return {'schema':'auro.unified.capability.v2','mode':mode,'network_used':bool(out.get('network_used',False)),'external_mutation':False,'result':out}
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=pathlib.Path);p.add_argument('--vault',type=pathlib.Path);p.add_argument('--root',type=pathlib.Path);p.add_argument('--threads',type=int,default=2)
 p.add_argument('mode',choices=sorted(MODES));p.add_argument('payload',help='JSON object, or - to read stdin');a=p.parse_args()
 import sys
 raw=sys.stdin.read(600000) if a.payload=='-' else a.payload
 if len(raw.encode())>600000:p.error('payload too large')
 vals=json.loads(raw)
 if a.mode in ('language','memory','sovereign'):
  import torch
  torch.set_num_threads(a.threads)
 rt=UnifiedRuntime(a.checkpoint)
 if a.vault:
  if a.mode!='memory':p.error('vault is only permitted for memory')
  from private_memory import Vault
  with Vault(a.vault,getpass.getpass('Vault passphrase: ')) as vault:out=rt.dispatch(a.mode,vals,vault=vault,root=a.root)
 else:out=rt.dispatch(a.mode,vals,root=a.root)
 print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
