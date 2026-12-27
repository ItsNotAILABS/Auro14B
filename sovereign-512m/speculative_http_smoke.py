import http.client,json,secrets,threading,argparse
from pathlib import Path
import torch
from hosted_chat import Engine,Server
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(6);torch.set_num_interop_threads(1)
digest=a.checkpoint.with_suffix('.pt.sha256').read_text().strip();engine=Engine(a.checkpoint,digest,'speculative-int8-fp32');token=secrets.token_urlsafe(32)
srv=Server(('127.0.0.1',0),engine,token,'http://localhost');thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
def req(method,path,body=None,authorized=True,origin='http://localhost'):
 c=http.client.HTTPConnection('127.0.0.1',srv.server_port,timeout=120);h={'Origin':origin,'Content-Type':'application/json'}
 if authorized:h['Authorization']='Bearer '+token
 c.request(method,path,body,h);r=c.getresponse();data=json.loads(r.read());status=r.status;c.close();return status,data
try:
 assert req('GET','/api/model',authorized=False)[0]==401
 code,m=req('GET','/api/model');assert code==200 and m['kernel_mode']=='speculative-int8-fp32' and m['checkpoint_sha256']==digest
 body=json.dumps({'question':'Explain a balance sheet.','history':[],'max_tokens':16});assert req('POST','/api/chat',body,origin='http://wrong')[0]==403
 code,out=req('POST','/api/chat',body);expected=json.loads((Path(__file__).parent/'evidence/512m-speculative-cpu.json').read_text())['rows'][0]['reference_ids']
 assert code==200 and out['answer']==engine.tokenizer.decode(expected) and out['generated_tokens']==len(expected) and out['speculation']['accepted']>0
 a.output.write_text(json.dumps({'status':'PASS','checkpoint_sha256':digest,'authenticated_model_http':200,'unauthenticated_http':401,'wrong_origin_http':403,'chat_http':code,'matched_expected_reference':True,'raw_output':out,'limits':'Loopback HTTP on test host; not cloud or production model certification.'},indent=2))
 print('PASS',out['seconds'],out['speculation'])
finally:srv.shutdown();srv.server_close();thread.join()
