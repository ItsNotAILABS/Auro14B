import {Wllama} from '@wllama/wllama';
import {installedGGUF} from './gguf-store.js';
let engine=null,info=null;
export async function unloadGGUF(){const old=engine;engine=null;info=null;if(old)await old.exit()}
export async function loadGGUF({model,mobile},emit){
 await unloadGGUF();
 const file=await installedGGUF(model);
 const start=performance.now();
 const runtime=new Wllama({'single-thread/wllama.wasm':location.origin+'/llama/single-thread/wllama.wasm','multi-thread/wllama.wasm':location.origin+'/llama/multi-thread/wllama.wasm'});
 try{
 emit('phase',{phase:'initializing',device:'llama.cpp WASM'});
 await runtime.loadModel([file],{n_ctx:mobile?768:2048,n_threads:1,n_batch:32});
 emit('phase',{phase:'checking',device:'llama.cpp WASM'});
 let count=0;
 const check=await runtime.createChatCompletion([{role:'user',content:'Say hello.'}],{nPredict:8,sampling:{temp:0},onNewToken:()=>{count++}});
 if(typeof check!=='string'||!check.trim()||count===0)throw Error('GGUF inference self-check produced no text');
 engine=runtime;
 info={model,dtype:'GGUF',device:'llama.cpp WASM',engine:'gguf',mobile:!!mobile,selfCheck:true,loadMs:performance.now()-start,bytes:file.size};
 return info;
 }catch(e){try{await runtime.exit()}catch{}throw e}
}
export async function generateGGUF({messages,maxTokens},emit){
 if(!engine)throw Error('Load GGUF first');
 const n=Math.min(info.mobile?128:512,Math.max(1,Number(maxTokens)||64));
 let history=messages.slice(-9);
 if(history[0]?.role==='assistant')history=history.slice(1);
 const budget=info.mobile?440:1400;
 let inputTokens=0;
 for(;;){inputTokens=(await engine.tokenize(history.map(m=>m.role+': '+m.content).join('\n'))).length+history.length*12+32;if(inputTokens<=budget||history.length<=1)break;history=history.slice(2)}
 if(inputTokens>budget)throw Error('Message exceeds GGUF context budget. Shorten the message.');
 emit('phase',{phase:'generating',device:info.device});
 const start=performance.now();let count=0,first=null,previous='';
 const text=await engine.createChatCompletion(history,{nPredict:n,sampling:{temp:0.65},onNewToken:(token,piece,currentText)=>{count++;if(first===null)first=performance.now()-start;if(typeof currentText==='string'){if(currentText.startsWith(previous))emit('chunk',{text:currentText.slice(previous.length)});previous=currentText}}});
 if(typeof text!=='string'||!text.trim()||count===0)throw Error('GGUF generated no response');
 const elapsedMs=performance.now()-start;
 return {text,info:{...info,inputTokens,generatedTokens:count,elapsedMs,firstTokenMs:first,tokensPerSecond:count*1000/Math.max(1,elapsedMs)}};
}
