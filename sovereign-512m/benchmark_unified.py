"""Compare actual checkpoint load-per-request with reused native model, exact generation parity."""
from pathlib import Path
import time,json,statistics,argparse
import torch
from unified_runtime import UnifiedRuntime
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
q=[{'question':x,'max_tokens':12} for x in ['Hello AURO.','What is finance?','¿Qué es la memoria?','Explain a database.','What is an API?','Hola.']]
def run(f):
 t0=time.perf_counter();o=f();return o,(time.perf_counter()-t0)*1000
cached=UnifiedRuntime(a.checkpoint);_,initial=run(cached.bundle)
cold=[];warm=[]
for i,payload in enumerate(q):
 if i%2:
  b,wb=run(lambda:cached.dispatch('language',payload));a1,ca=run(lambda:UnifiedRuntime(a.checkpoint).dispatch('language',payload))
 else:
  a1,ca=run(lambda:UnifiedRuntime(a.checkpoint).dispatch('language',payload));b,wb=run(lambda:cached.dispatch('language',payload))
 assert a1==b
 cold.append(ca);warm.append(wb)
receipt={'schema':'auro.high-level-runtime.bench.v2','checkpoint':cached.dispatch('sovereign',{})['result']['checkpoint_sha256'],'requests':len(q),'cold_load_ms':initial,'median_load_each_request_ms':statistics.median(cold),'median_reused_model_ms':statistics.median(warm),'paired_ms':list(zip(cold,warm)),'speedup':statistics.median(cold)/statistics.median(warm),'exact_output_parity':True,'limitations':'6 short greedy prompts, local CPU, OS filesystem cache warm, process not restarted. This measures model lifetime management not low-level kernel throughput.'}
a.output.write_text(json.dumps(receipt,indent=2));print(receipt)
