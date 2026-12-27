import {route} from './tools.mjs';
const $=id=>document.getElementById(id),read=path=>fetch('./'+path+'.json').then(r=>r.json());
const rules=await read('routes'),workers=new Map(),names=['mini','auro'];
const examples={
 Margin:'Sales are 125 and cost of goods sold is 80. What is gross margin as a percentage?',
 Equity:'Equity assets 750 liabilities 275',Profit:'Profit purchase 80 sale 125',
 LTV:'LTV loan 120 collateral 200',Spread:'Spread bid 99 ask 101',Arithmetic:'123.45 * 12',
 Español:'Margen bruto ventas 125 costo 80'
};
function clear(){
 $('results').replaceChildren();$('final').value='';$('review').hidden=true;$('status').textContent='Ready for a local task.'
}
for(const [name,text] of Object.entries(examples)){
 const b=document.createElement('button');b.textContent=name;b.onclick=()=>{clear();$('task').value=text};$('examples').append(b)
}
function busy(on){
 for(const el of document.querySelectorAll('input,button,textarea,select'))el.disabled=on;
 for(const o of $('target').options)o.disabled=o.value==='both'?workers.size!==2:o.value!=='math'&&!workers.has(o.value);
 if($('target').selectedOptions[0]?.disabled)$('target').value='math'
}
function request(w,data){
 return new Promise((resolve,reject)=>{
  const timer=setTimeout(()=>reject(Error('Timed out. Please reload the model.')),240000);
  w.onerror=()=>{clearTimeout(timer);reject(Error('Worker failed. Check available memory.'))};
  w.onmessage=({data:m})=>{
   if(m.type==='token')return;
   clearTimeout(timer);
   if(m.type==='error')reject(Error(m.message));else resolve(m.model||m.result)
  };
  w.postMessage(data,data.buffer?[data.buffer]:[])
 })
}
function unload(k){workers.get(k)?.terminate();workers.delete(k);$(k+'State').textContent='No weights loaded'}
for(const k of names)$(k).onchange=async e=>{
 const files=[...e.target.files];if(!files.length)return;
 e.target.value='';clear();busy(true);unload(k);
 const state=$(k+'State');state.textContent='Checking private weights…';
 let w;
 try{
  w=new Worker('./worker.mjs',{type:'module'});
  const layout=await read(k+'-layout');
  let data={type:'load',layout,files};
  if(k==='mini'&&files.length===1&&files[0].size!==layout.size){
   const release=await read('release');if(files[0].size!==release.artifact_bytes)throw Error('Wrong file size');
   data={type:'load',buffer:await files[0].arrayBuffer(),release}
  }
  const model=await request(w,data);
  state.textContent='Verified · '+model.checkpoint_sha256.slice(0,16)+'…';
  workers.set(k,w);$('target').value=workers.size===2?'both':k;
 }catch(err){w?.terminate();state.textContent=err.message}
 finally{busy(false)}
};
$('unload').onclick=()=>{names.forEach(unload);busy(false);clear()};
$('task').oninput=$('target').onchange=clear;
$('clear').onclick=()=>{clear();$('task').value=''};
$('reject').onclick=()=>{clear();$('status').textContent='Rejected. No output shared.'};
$('copy').onclick=async()=>{
 if(!$('final').value.trim())return;
 try{await navigator.clipboard.writeText($('final').value);$('status').textContent='Copied to clipboard. Nothing sent.'}
 catch{$('final').select();$('status').textContent='Copy the selected text manually.'}
};
function card(title,value,detail){
 const box=document.createElement('div');box.className='model';
 for(const [tag,t] of [['h3',title],['strong',value],['p',detail]]){
  const el=document.createElement(tag);el.textContent=t;box.append(el)
 }
 $('results').append(box)
}
$('run').onclick=async()=>{
 clear();busy(true);
 try{
  const task=$('task').value.trim(),target=$('target').value;
  if(!task)throw Error('Enter a task or select a calculation.');
  const tool=route(task,rules);
  let brief=task;
  if(tool){
   card('Calculator · '+tool.operation,tool.answer,tool.formula+'\n'+Object.entries(tool.inputs).map(([k,v])=>k+' = '+v).join(' · '));
   $('final').value=tool.operation.replaceAll('_',' ')+': '+tool.answer;
   brief+='\nCalculator result: '+tool.answer+'. Formula: '+tool.formula+'. Explain the result.'
  }else if(target==='math')throw Error('No matching calculation. Choose a template above and edit the numbers.');
  if(target!=='math'){
   for(const k of target==='both'?names:[target]){
    $('status').textContent='Running '+k+' on your CPU…';
    try{
     const result=await request(workers.get(k),{type:'generate',question:brief,history:[],maxTokens:24});
     card((k==='mini'?'NOVAMINI':'AURO')+' · unverified draft',result.answer||'[Empty output]',result.generated_tokens+' tokens · first token '+Math.round(result.ttft_ms)+' ms · '+result.checkpoint_sha256.slice(0,16)+'…')
    }catch(err){if(err.message.includes('Timed out')||err.message.includes('Worker failed'))unload(k);card(k+' · failed','',err.message)}
   }
  }
  $('review').hidden=false;$('status').textContent=(tool?'Check inputs and formula.':'No calculator match. Treat all text as unverified.')+' Your review is required.'
 }catch(e){$('status').textContent=e.message}
 finally{busy(false)}
};
