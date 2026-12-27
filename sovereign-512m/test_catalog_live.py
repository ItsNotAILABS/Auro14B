"""Native model catalog integration, including memory-efficient 512M sequential switch."""
import json,tempfile,torch,time,resource
from pathlib import Path
from studio_server import Studio,DEFAULT
torch.set_num_threads(4);receipt=[]
with tempfile.TemporaryDirectory() as d:
 s=Studio(DEFAULT,Path(d)/'private')
 catalog=s.perform('models',{})['models'];print('CATALOG',[(x['id'],x['bytes']) for x in catalog],flush=True)
 for key in ('finance-int8','quality-6m','preference-6m','growth-25m','growth-512m','finance-6m'):
  now=time.monotonic();status=s.perform('model_select',{'id':key});out=s.perform('language',{'question':'Hello AURO, what is a quote?','max_tokens':12})
  receipt.append({'id':key,'parameter_count':status['parameters'],'sha256':status['checkpoint_sha256'],'format':status['weight_format'],'raw_native_reply':out['answer'],'elapsed_seconds':time.monotonic()-now,'peak_rss_kib_process':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss});print(receipt[-1],flush=True)
 try:s.perform('model_select',{'id':'../../private'})
 except ValueError:denied=True
 else:denied=False
 assert denied and s.perform('status',{})['parameters']==6689024
 Path('evidence/v5-catalog-live.json').write_text(json.dumps({'checks':receipt,'path_escape_denied':denied,'scope':'Actual native CPU sequential model load and generation, one loaded model at a time, streamed quantized restore'},indent=2))
