"""Load exact native checkpoint, run HTTP auth and one genuine generation."""
import argparse,json,http.client,secrets,threading
from pathlib import Path
import torch
from hosted_chat import Engine,Server
from auro_foundry.training import _sha256_file
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(6);torch.set_num_interop_threads(1)
sha=a.checkpoint.with_suffix('.pt.sha256').read_text().strip();assert sha==_sha256_file(a.checkpoint);engine=Engine(a.checkpoint,sha);token=secrets.token_urlsafe(32);srv=Server(('127.0.0.1',0),engine,token,'http://localhost');thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
def request(method,path,body=None,authorized=True):
 headers={'Origin':'http://localhost','Content-Type':'application/json'}
 if authorized:headers['Authorization']='Bearer '+token
 c=http.client.HTTPConnection('127.0.0.1',srv.server_port,timeout=120);c.request(method,path,body,headers);r=c.getresponse();data=r.read();status=r.status;c.close();return status,data
try:
 assert request('GET','/')[0]==200;assert request('GET','/api/model',authorized=False)[0]==401;code,b=request('GET','/api/model');assert code==200 and json.loads(b)['checkpoint_sha256']==sha;code,b=request('POST','/api/chat',json.dumps({'question':'What is a backup?','history':[],'max_tokens':12}));assert code==200;out=json.loads(b);assert out['generated_tokens']>0 and out['model']['checkpoint_sha256']==sha;receipt={'status':'PASS','checkpoint_sha256':sha,'model':engine.meta,'root_http':200,'unauthenticated_model_http':401,'native_chat_http':code,'raw_output':out,'limits':'Local HTTP smoke, not actual cloud deployment or quality certification.'};a.output.write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
finally:srv.shutdown();srv.server_close();thread.join()
