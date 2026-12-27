"""Authenticated CPU-only chat listener for an existing TLS reverse proxy.
No vault, tools, remote provider, model switching, or prompt persistence.
"""
import argparse, hashlib, hmac, json, os, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
ROOT=Path(__file__).resolve().parent
STATIC={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8')}
SYSTEM="You are AURO, a helpful local assistant. Reply in the user's language. Explain clearly and verify claims. Do not invent access or actions."
class Engine:
    def __init__(self,checkpoint,expected_sha,kernel="reference"):
        import torch
        self.torch=torch;self.digest=_sha256_file(checkpoint)
        if not hmac.compare_digest(self.digest,expected_sha):raise ValueError('Checkpoint does not match configured SHA256')
        self.model,self.tokenizer,meta,_=load_model(checkpoint,'cpu')
        self.draft=None
        if kernel=='speculative-int8-fp32':
            from speculative_cpu import pack_dynamic
            gate=json.loads((ROOT/'evidence'/'512m-speculative-cpu.json').read_text())
            if not gate.get('passed') or gate['checkpoint_sha256']!=self.digest or gate['threads']!=torch.get_num_threads():
                raise ValueError('Speculative experiment requires its pinned, matching six-thread parity receipt')
            if 'fbgemm' not in torch.backends.quantized.supported_engines:raise ValueError('FBGEMM unavailable')
            torch.backends.quantized.engine='fbgemm'
            self.draft,_,_,_=load_model(checkpoint,'cpu');pack_dynamic(self.draft)
        elif kernel!='reference':
            from auro_foundry.cpu_kernels import optimize_cpu
            optimize_cpu(self.model,kernel)
        self.meta={'kernel_mode':kernel,'model_id':meta['model_id'],'parameters':meta['parameters'],'checkpoint_sha256':self.digest,'context':self.model.config.max_seq_len,'weight_format':meta['weight_format'],'device':'cpu','research_alpha':True}
    def generate(self,question,history,new_tokens):
        t,m=self.tokenizer,self.model
        if not isinstance(question,str) or not 0<len(question.encode())<=2048 or not isinstance(history,list) or len(history)>6 or type(new_tokens)!=int or not 1<=new_tokens<=64:raise ValueError('Invalid chat bounds')
        if any(not isinstance(h,dict) or set(h)!={'user','assistant'} or any(not isinstance(v,str) or len(v.encode())>2048 for v in h.values()) for h in history):raise ValueError('Invalid chat history')
        prefix=[t.bos_id,t.control_id('<system>'),*t.encode(SYSTEM)];current=[t.control_id('<user>'),*t.encode(question),t.control_id('<assistant>')];limit=m.config.max_seq_len-new_tokens-len(prefix)-len(current)
        if limit<0:raise ValueError('Dense context exceeded')
        recent=[]
        for h in reversed(history):
            pair=[t.control_id('<user>'),*t.encode(h['user']),t.control_id('<assistant>'),*t.encode(h['assistant']),t.eos_id]
            if len(pair)+len(recent)>limit:break
            recent=pair+recent
        ids=prefix+recent+current;start=time.monotonic()
        stats=None
        with self.torch.inference_mode():
            if self.draft is not None:
                from speculative_cpu import greedy_speculate
                generated,stats=greedy_speculate(m,self.draft,ids,max_new_tokens=new_tokens,eos=t.eos_id)
            else:
                g=m.generate(self.torch.tensor([ids]),max_new_tokens=new_tokens,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=t.eos_id)
                generated=g[0,len(ids):].tolist()
        return {'answer':t.decode(generated),'generated_tokens':len(generated),'seconds':time.monotonic()-start,'history_tokens':len(recent),'model':self.meta,'speculation':stats,'verified':False,'warning':'Experimental native output; verify claims independently.'}
class Server(ThreadingHTTPServer):
    daemon_threads=True;request_queue_size=8
    def __init__(self,addr,engine,token,origin):
        self.engine=engine;self.token=token;self.origin=origin;self.inference=threading.BoundedSemaphore(1);self.connections=threading.BoundedSemaphore(8);super().__init__(addr,Handler)
    def process_request(self,request,address):
        if not self.connections.acquire(blocking=False):request.close();return
        try:super().process_request(request,address)
        except BaseException:self.connections.release();raise
    def process_request_thread(self,request,address):
        try:super().process_request_thread(request,address)
        finally:self.connections.release()
class Handler(BaseHTTPRequestHandler):
    def setup(self):super().setup();self.connection.settimeout(15)
    def log_message(self,*args):pass
    def send(self,status,data,typ):
        self.send_response(status);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer');self.send_header('X-Frame-Options','DENY');self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'");self.end_headers();self.wfile.write(data)
    def json(self,status,obj):self.send(status,json.dumps(obj,ensure_ascii=False,allow_nan=False).encode(),'application/json; charset=utf-8')
    def auth(self):return hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+self.server.token)
    def do_GET(self):
        if self.path=='/healthz':return self.json(200,{'ready':True,'device':'cpu'})
        if self.path=='/api/model':return self.json(200,self.server.engine.meta) if self.auth() else self.json(401,{'error':'Access token required'})
        if self.path not in STATIC:return self.json(404,{'error':'Not found'})
        f,typ=STATIC[self.path];self.send(200,(ROOT/'hosted'/f).read_bytes(),typ)
    def do_POST(self):
        if self.path!='/api/chat':return self.json(404,{'error':'Not found'})
        if self.headers.get('Origin')!=self.server.origin:return self.json(403,{'error':'Origin denied'})
        if not self.auth():return self.json(401,{'error':'Access token required'})
        if self.headers.get_content_type()!='application/json' or 'Transfer-Encoding' in self.headers:return self.json(415,{'error':'JSON required'})
        try:n=int(self.headers.get('Content-Length','0'))
        except ValueError:n=0
        if not 0<n<=20000:return self.json(413,{'error':'Request exceeds bounds'})
        if not self.server.inference.acquire(blocking=False):return self.json(429,{'error':'Model busy; retry later'})
        try:
            def pairs(items):
                d={}
                for k,v in items:
                    if k in d:raise ValueError('Duplicate JSON key')
                    d[k]=v
                return d
            raw=self.rfile.read(n)
            if len(raw)!=n:raise ValueError('Incomplete body')
            data=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Invalid number')))
            if not isinstance(data,dict) or set(data)!={'question','history','max_tokens'}:raise ValueError('Invalid schema')
            self.json(200,self.server.engine.generate(data['question'],data['history'],data['max_tokens']))
        except (ValueError,TypeError,UnicodeError,KeyError):self.json(400,{'error':'Invalid request or context limit'})
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception:self.json(500,{'error':'Native inference failed'})
        finally:self.server.inference.release()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=int(os.getenv('PORT','7860')));p.add_argument('--threads',type=int,default=2);a=p.parse_args();token=os.getenv('AURO_ACCESS_TOKEN','');origin=os.getenv('AURO_PUBLIC_ORIGIN','')
    parsed=urlsplit(origin)
    if len(token)<32 or not token.isascii() or not all(c.isalnum() or c in '-_' for c in token):p.error('AURO_ACCESS_TOKEN must be a random URL-safe token, minimum 32 chars')
    if parsed.scheme not in ('http','https') or not parsed.netloc or parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:p.error('Set exact AURO_PUBLIC_ORIGIN without trailing slash')
    if a.host not in ('127.0.0.1','::1') and parsed.scheme!='https':p.error('Remote binding requires HTTPS origin behind trusted TLS proxy')
    if len(a.sha256)!=64 or any(c not in '0123456789abcdef' for c in a.sha256) or not 1<=a.threads<=32:p.error('Invalid SHA256 or CPU thread count')
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);engine=Engine(a.checkpoint,a.sha256,os.getenv('AURO_CPU_KERNEL_MODE','reference'))
    with Server((a.host,a.port),engine,token,origin) as srv:
        print('AURO native CPU chat is ready',flush=True);srv.serve_forever()
if __name__=='__main__':main()

