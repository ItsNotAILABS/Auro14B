"""AURO Studio: loopback-only single-user local web application.
Random launch token, strict Host and Origin, bounded JSON, no external telemetry.
Private vault passphrase is request-local; no secret is persisted by the server.
"""
import argparse,base64, hashlib,hmac,json, os,secrets,socket,stat,threading,time,webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from unified_runtime import UnifiedRuntime
from local_reference import ReferenceIndex
from private_memory import Vault
from world_sources import SOURCES
ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT/'runs/finance-production-native/final.pt'
LIMIT=3*1024*1024
STATIC={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8')}
class Studio:
 def __init__(self,checkpoint,state,*,world_transport=None):
  import torch
  self.runtime=UnifiedRuntime(checkpoint);self.index=ReferenceIndex();self.transport=world_transport
  self.state=Path(state).expanduser().absolute()
  self.state.mkdir(parents=True,exist_ok=True,mode=0o700)
  st=os.lstat(self.state)
  if not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode&0o077:raise ValueError('State folder must be owned and private (0700).')
  self.vault=self.state/'memory.db';self.lock=threading.RLock()
 def exact(self,d,fields):
  if not isinstance(d,dict) or set(d)!=set(fields):raise ValueError('Unexpected or missing request fields.')
 def perform(self,mode,p):
  with self.lock:return self._perform(mode,p)
 def _perform(self,mode,p):
  if mode=='models':
   self.exact(p,());from model_catalog import entries
   return {'models':entries(self.runtime.checkpoint)}
  if mode=='model_select':
   self.exact(p,('id',));from model_catalog import resolve
   import gc
   path=resolve(p['id']);old=self.runtime.checkpoint
   # Release the old native model before loading another. Restore on load failure.
   self.runtime=UnifiedRuntime(path);gc.collect()
   try:self.runtime.bundle()
   except Exception:
    self.runtime=UnifiedRuntime(old);raise ValueError('Model failed integrity or loading checks; previous selection restored.')
   return self._perform('status',{})
  if mode=='status':
   self.exact(p,());return {**self.runtime.dispatch('sovereign',{})['result'],'vault_exists':self.vault.exists(),'public_sources':SOURCES,'research_alpha':True}
  if mode=='assist':
   if set(p)=={'question'}:p={**p,'history':[]}
   self.exact(p,('question','history'));from inner_engines import answer
   return answer(p['question'],self.index,self.runtime,p['history'])
  if mode=='reference':
   self.exact(p,('question','language'));return self.index.search(p['question'],p['language'])
  if mode=='engineer_build':
   self.exact(p,('template',));from engineer_workbench import build
   return build(p['template'])
  if mode in ('language','finance','finance_question','engineer'):
   return self.runtime.dispatch(mode,p)['result']
  if mode=='world_research':return self.runtime.dispatch(mode,p,world_transport=self.transport)['result']
  if mode.startswith('memory_'):
   allowed={'memory_create':('passphrase','confirmation'),'memory_stats':('passphrase','project'),'memory_save':('passphrase','project','source','text','retention','approved'),'memory_import':('passphrase','project','filename','base64','retention','approved'),'memory_search':('passphrase','project','question'),'memory_forget':('passphrase','project','record_id','approved')}
   if mode not in allowed:raise ValueError('Unknown memory operation.')
   self.exact(p,allowed[mode]);pw=p['passphrase']
   if mode=='memory_create' and pw!=p['confirmation']:raise ValueError('Passphrases do not match.')
   with self.lock:
    if mode=='memory_create':
     if self.vault.exists():raise ValueError('Vault already exists; unlock it instead.')
     with Vault(self.vault,pw,create=True):return {'status':'created','local_only':True}
    with Vault(self.vault,pw) as v:
     project=p['project']
     if mode=='memory_stats':return {'status':'unlocked',**v.stats(project)}
     if mode=='memory_search':return self.runtime.dispatch('memory',{'project':project,'question':p['question'],'budget':300},vault=v)['result']
     if mode=='memory_forget':return v.forget(p['record_id'],project=project,approved=p['approved'])
     if p['approved'] is not True:raise ValueError('Explicit save approval required.')
     if mode=='memory_save':return v.ingest(p['text'],project=project,source=p['source'],retention=p['retention'],approved=True)
     filename=p['filename']
     if not isinstance(filename,str) or not filename or len(filename.encode())>256 or Path(filename).name!=filename or '\\' in filename:raise ValueError('File name rejected.')
     if not isinstance(p['base64'],str) or len(p['base64'])>2800000:raise ValueError('Document exceeds 2 MiB.')
     raw=base64.b64decode(p['base64'],validate=True)
     if not 0<len(raw)<=2*1024*1024:raise ValueError('Document exceeds 2 MiB.')
     ext=Path(filename).suffix.lower()
     if ext in ('.pdf','.docx'):
      from document_text import extract_document
      text=extract_document(raw,ext[1:]);basis='extracted_document_text'
     elif ext in ('.txt','.md','.csv','.json','.jsonl'):
      text=raw.decode('utf8');basis='original_utf8_text'
     else:raise ValueError('Unsupported document type.')
     if '\0' in text:raise ValueError('Binary document rejected.')
     return v.ingest(text,project=project,source=filename,source_hash=hashlib.sha256(raw).hexdigest(),offset_basis=basis,retention=p['retention'],approved=True)
  raise ValueError('Unknown or unavailable capability.')
class Server(ThreadingHTTPServer):
 daemon_threads=True;request_queue_size=16
 def __init__(self,studio,port=0):
  self.studio=studio;self.token=secrets.token_urlsafe(32);self.slots=threading.BoundedSemaphore(4)
  super().__init__(('127.0.0.1',port),Handler);self.origin='http://127.0.0.1:'+str(self.server_port)
 def process_request(self,request,client_address):
  if not self.slots.acquire(blocking=False):
   request.close();return
  try:super().process_request(request,client_address)
  except BaseException:self.slots.release();raise
 def process_request_thread(self,request,client_address):
  try:super().process_request_thread(request,client_address)
  finally:self.slots.release()
class Handler(BaseHTTPRequestHandler):
 protocol_version='HTTP/1.0'
 def setup(self):super().setup();self.connection.settimeout(20)
 def log_message(self,*args):pass
 def send_bytes(self,code,body,typ):
  self.send_response(code);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('X-Frame-Options','DENY');self.send_header('Referrer-Policy','no-referrer');self.send_header('Permissions-Policy','camera=(), microphone=(), geolocation=()');self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'");self.end_headers();self.wfile.write(body)
 def reply(self,code,obj):self.send_bytes(code,json.dumps(obj,ensure_ascii=False,allow_nan=False).encode(),'application/json; charset=utf-8')
 def host_ok(self):return self.headers.get('Host')==self.server.origin.split('://')[1]
 def do_GET(self):
  if not self.host_ok():return self.reply(403,{'error':'Invalid local host.'})
  if self.path not in STATIC:return self.reply(404,{'error':'Not found.'})
  file,typ=STATIC[self.path];self.send_bytes(200,(ROOT/'studio'/file).read_bytes(),typ)
 def do_POST(self):
  if not self.host_ok() or self.headers.get('Origin')!=self.server.origin:return self.reply(403,{'error':'Local origin required.'})
  given=self.headers.get('Authorization','')
  if not hmac.compare_digest(given,'Bearer '+self.server.token):return self.reply(401,{'error':'Open the launch URL printed in your terminal.'})
  if self.path!='/api/run':return self.reply(404,{'error':'Not found.'})
  if self.headers.get_content_type()!='application/json' or 'Transfer-Encoding' in self.headers:return self.reply(415,{'error':'Bounded JSON only.'})
  try:n=int(self.headers.get('Content-Length','-1'))
  except ValueError:n=-1
  if not 0<n<=LIMIT:return self.reply(413,{'error':'Request size exceeded.'})
  def pairs(xs):
   r={}
   for k,v in xs:
    if k in r:raise ValueError('Duplicate JSON key.')
    r[k]=v
   return r
  try:
   raw=self.rfile.read(n)
   if len(raw)!=n:raise ValueError('Incomplete request.')
   data=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Invalid JSON number.')))
   if not isinstance(data,dict) or set(data)!= {'mode','payload'} or not isinstance(data['mode'],str):raise ValueError('Invalid request.')
   result=self.server.studio.perform(data['mode'],data['payload'])
   return self.reply(200,{'ok':True,'result':result})
  except (ValueError,TypeError,KeyError,UnicodeError,ArithmeticError,FileNotFoundError,FileExistsError) as e:
   # No returned tracebacks or raw user content from arbitrary exceptions.
   msg=str(e) if isinstance(e,ValueError) and len(str(e))<=180 else 'Invalid input, wrong passphrase, or unavailable local data.'
   if any(x in msg.casefold() for x in ('invalid literal','codec','base64','json','unicode','file not found')):msg='Invalid input or unsupported document.'
   return self.reply(400,{'error':msg})
  except (OSError,TimeoutError):return self.reply(502,{'error':'Local resource or public source unavailable.'})
  except Exception:return self.reply(500,{'error':'Operation failed. No external action was performed.'})
def main():
 p=argparse.ArgumentParser(description='AURO Studio — local research alpha');p.add_argument('--checkpoint',type=Path,default=DEFAULT);p.add_argument('--state',type=Path,default=Path.home()/'.auro-studio');p.add_argument('--port',type=int,default=0);p.add_argument('--threads',type=int,default=2);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
 import torch
 torch.set_num_threads(a.threads);studio=Studio(a.checkpoint,a.state);studio.runtime.bundle()
 with Server(studio,a.port) as srv:
  url=srv.origin+'/#'+srv.token
  print('AURO Studio ready. Keep the following private launch URL local:\n'+url,flush=True)
  if not a.no_browser:webbrowser.open(url)
  try:srv.serve_forever()
  except KeyboardInterrupt:pass
if __name__=='__main__':main()
