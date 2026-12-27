import sys, threading, functools, http.server, json, os
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]/'public'
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(http.server.SimpleHTTPRequestHandler,directory=str(root)))
threading.Thread(target=server.serve_forever,daemon=True).start()
base=Path(sys.argv[1])
receipt=json.loads(Path('evidence/delegation-mcp.json').read_text())
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH','/usr/bin/chromium'),args=['--no-sandbox'])
 page=browser.new_page()
 page.goto(f'http://127.0.0.1:{server.server_port}/')
 page.eval_on_selector('#artifact','el=>{el.onchange=null;el.multiple=true}')
 for key,pattern in [('mini','NOVA*.zip'),('auro','AURO-512M-Continual-v6-FP16.zip.part*')]:
  page.set_input_files('#artifact',list(base.glob(pattern)))
  out=page.evaluate('''async ([key,q])=>{
   const worker=new Worker('./worker.mjs',{type:'module'}), layout=await fetch('./'+key+'-layout.json').then(r=>r.json())
   return new Promise((resolve,reject)=>{
    worker.onmessage=({data:m})=>{
     if(m.type==='loaded')worker.postMessage({type:'generate',question:q,maxTokens:16,history:[]})
     if(m.type==='error')reject(Error(m.message))
     if(m.type==='done'){worker.terminate();resolve(m.result)}
    };worker.onerror=e=>reject(Error(e.message));
    worker.postMessage({type:'load',layout,files:[...document.querySelector('#artifact').files]})
   })
  }''',[key,receipt['task']])
  print(key,out,flush=True)
  assert out['answer']==receipt['result']['drafts'][key]['answer']
 browser.close()
server.shutdown()
