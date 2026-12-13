import './style.css';
import {inspectFile} from './byte-lab.js';
const $=id=>document.getElementById(id);
const worker=new Worker(new URL('./model-worker.js',import.meta.url),{type:'module'});
let active=null,busy=false,receipt=null,pending=null,ready=false;
const CACHE='auro-import-v1';
function addLocal(model,name){const opt=document.createElement('option');opt.value=model;opt.textContent=name+' (local)';opt.dataset.local='true';$('model').append(opt)}
try{for(const m of JSON.parse(localStorage.getItem('auro-imports-v1')||'[]'))addLocal(m.model,m.name)}catch{}
let messages=[];
try{messages=JSON.parse(localStorage.getItem('auro-chat-v1')||'[]').filter(m=>['user','assistant'].includes(m.role)&&typeof m.content==='string').slice(-20)}catch{}
function save(){try{localStorage.setItem('auro-chat-v1',JSON.stringify(messages.slice(-20)))}catch(e){$('status').textContent='Chat storage unavailable: '+e.message}}
function bubble(m){const el=document.createElement('div');el.className='message '+m.role;const label=document.createElement('small');label.textContent=m.role==='user'?'You':'AURO';const body=document.createElement('div');body.textContent=m.content;el.append(label,body);$('messages').append(el);return body}
function render(){$('messages').replaceChildren();messages.forEach(bubble)}
function controls(){for(const id of ['download','offline','import','unload','clear'])$(id).disabled=busy;$('send').disabled=busy||!active;$('benchmark').disabled=busy||!active;$('export').disabled=!receipt}
function rpc(action,args={},onChunk){
 if(pending)return Promise.reject(Error('Worker busy'));
 return new Promise((resolve,reject)=>{
  const id=crypto.randomUUID();
  pending={id,resolve,reject,onChunk};
  worker.postMessage({id,action,...args});
 });
}
worker.onmessage=({data:d})=>{if(!pending||d.id!==pending.id)return;
 if(d.type==='progress'){const p=d.progress;$('loadStatus').textContent=[p.status,p.file,p.progress==null?'':Math.round(p.progress)+'%'].filter(Boolean).join(' · ');$('progress').value=p.progress||0;return}
 if(d.type==='notice'){$('loadStatus').textContent=d.notice;return}
 if(d.type==='chunk'){pending.onChunk?.(d.text);return}
 const p=pending;pending=null;if(d.type==='error')p.reject(Error(d.error));else p.resolve(d);
};
worker.onerror=e=>{active=null;ready=false;const p=pending;pending=null;p?.reject(Error(e.message||'Worker stopped'));$('status').textContent='Worker stopped. Reload the app.';controls()};
async function task(fn){if(busy)return;busy=true;controls();try{await fn()}catch(e){$('status').textContent=e.message;$('loadStatus').textContent=e.message}finally{busy=false;controls()}}
function tab(id){document.querySelectorAll('.screen').forEach(x=>x.hidden=x.id!==id);document.querySelectorAll('[data-tab]').forEach(x=>x.classList.toggle('selected',x.dataset.tab===id))}
document.querySelectorAll('[data-tab]').forEach(x=>x.onclick=()=>tab(x.dataset.tab));
async function load({model=$('model').value,download=false,local=false}={}){
 active=null;$('active').textContent='Loading model…';$('progress').value=0;
 try{const r=await rpc('load',{model,dtype:$('dtype').value,backend:$('backend').value,download,local});
 active=r.info;$('active').textContent=active.model+' · '+active.dtype+' · '+active.device.toUpperCase();$('loadStatus').textContent='Loaded in '+Math.round(active.loadMs)+' ms';$('progress').value=100;$('status').textContent='On-device inference active';tab('chat');
 }catch(e){$('active').textContent='No model loaded';throw e}
}
$('download').onclick=()=>task(()=>load({download:true}));
$('offline').onclick=()=>task(()=>load());
$('unload').onclick=()=>task(async()=>{await rpc('unload');active=null;$('active').textContent='No model loaded';$('loadStatus').textContent='Model released; cache retained'});
$('clear').onclick=()=>{messages=[];save();render()};
$('composer').onsubmit=e=>{e.preventDefault();if(!active||busy)return;const prompt=$('prompt').value.trim();if(!prompt)return;
 task(async()=>{const next=[...messages,{role:'user',content:prompt}];$('prompt').value='';bubble(next.at(-1));const output=bubble({role:'assistant',content:''});
 try{const r=await rpc('generate',{messages:next,maxTokens:128},t=>output.textContent+=t);output.textContent=r.text;messages=[...next,{role:'assistant',content:r.text}];save();$('status').textContent='Local · '+r.info.tokensPerSecond.toFixed(1)+' tokens/s'}
 catch(e){render();$('prompt').value=prompt;throw e}});
};
$('import').onclick=()=>task(async()=>{
 if(!ready)throw Error('Offline service worker not ready. Open via HTTPS and reload.');
 const name=$('importId').value.trim(),files=Array.from($('importFiles').files);
 if(!/^[\w-]{1,64}$/.test(name)||!files.length)throw Error('Choose files and a valid local model name');
 const names=new Set(files.map(f=>f.name));if(names.size!==files.length||!names.has('config.json')||!names.has('tokenizer.json')||!files.some(f=>f.name.endsWith('.onnx')))throw Error('A complete export with unique filenames, config.json, tokenizer.json and ONNX weights is required');
 if(files.some(f=>!/^[-\w.]+$/.test(f.name)||f.name==='.'||f.name==='..'))throw Error('Invalid filename');
 const model=name+'-'+crypto.randomUUID(),cache=await caches.open(CACHE),written=[];
 try{for(const f of files){const path='/models/'+model+'/'+(/\.onnx(?:_data|\.data)?$/.test(f.name)?'onnx/':'')+f.name;await cache.put(path,new Response(f,{headers:{'Content-Type':'application/octet-stream'}}));written.push(path)}
 $('importStatus').textContent='Imported '+files.length+' files';await load({model,local:true});addLocal(model,name);try{const list=JSON.parse(localStorage.getItem('auro-imports-v1')||'[]');list.push({model,name});localStorage.setItem('auro-imports-v1',JSON.stringify(list))}catch{}
 }catch(e){for(const path of written)await cache.delete(path);$('importStatus').textContent='Import/load failed: '+e.message;throw e}
});
$('offline').onclick=()=>task(()=>load({local:$('model').selectedOptions[0]?.dataset.local==='true'}));
$('download').onclick=()=>task(()=>load({download:true,local:$('model').selectedOptions[0]?.dataset.local==='true'}));
$('benchmark').onclick=()=>task(async()=>{
 const tokens=Math.max(8,Math.min(128,Number($('tokens').value)||32)),prompt='Explain how a hash function works in three concise sentences.';
 const rows=[];$('results').replaceChildren();
 for(let i=0;i<3;i++){const r=await rpc('generate',{messages:[{role:'user',content:prompt}],maxTokens:tokens});rows.push(r.info);const el=document.createElement('div');el.className='result';el.textContent='Trial '+(i+1)+' · '+r.info.generatedTokens+' tokens · '+r.info.tokensPerSecond.toFixed(2)+' t/s · '+Math.round(r.info.elapsedMs)+' ms';$('results').append(el)}
 receipt={schema:'auro.mobile.bench.v1',at:new Date().toISOString(),model:active,prompt,maxNewTokens:tokens,trials:rows,meanTokensPerSecond:rows.reduce((s,r)=>s+r.tokensPerSecond,0)/rows.length,scope:'generation only; not a model quality benchmark'};
 $('status').textContent='Benchmark completed';
});
function exportJson(data,name){const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$('export').onclick=()=>receipt&&exportJson(receipt,'auro-benchmark.json');
const lab=document.createElement('article');lab.innerHTML='<h2>Atomic byte laboratory</h2><p>Sample the first MiB of a model or other binary. Compare reversible bit-plane transpose against raw gzip. This does not alter a model or prove inference gains.</p><input type="file" id="byteFile"><button id="byteRun">Inspect bytes</button><pre id="byteResult" style="white-space:pre-wrap;overflow-wrap:anywhere"></pre><button id="byteExport" disabled>Export byte receipt</button>';$('lab').append(lab);
let byteReceipt=null;$('byteRun').onclick=()=>task(async()=>{const f=$('byteFile').files[0];if(!f)throw Error('Choose a binary file');byteReceipt=await inspectFile(f);$('byteResult').textContent=JSON.stringify(byteReceipt,null,2);$('byteExport').disabled=false});
$('byteExport').onclick=()=>byteReceipt&&exportJson(byteReceipt,'auro-byte-receipt.json');
async function storage(){if(navigator.storage?.estimate){const s=await navigator.storage.estimate();$('storage').textContent='Origin storage: '+Math.round((s.usage||0)/1048576)+' MiB used / '+Math.round((s.quota||0)/1048576)+' MiB estimated'}else $('storage').textContent='Storage estimates unavailable'}
$('persist').onclick=()=>task(async()=>{$('status').textContent=await navigator.storage?.persist?.()?'Persistent storage granted':'Persistent storage not granted';await storage()});
$('device').textContent=navigator.gpu?'GPU available':'CPU / WASM';
render();controls();storage().catch(()=>{});
if('serviceWorker'in navigator){navigator.serviceWorker.register('/sw.js').then(()=>navigator.serviceWorker.ready).then(()=>{ready=!!navigator.serviceWorker.controller;navigator.serviceWorker.addEventListener('controllerchange',()=>ready=true);if(!ready)$('status').textContent='Offline shell installed; reload to enable import.'}).catch(e=>$('status').textContent='Offline setup failed: '+e.message)}
