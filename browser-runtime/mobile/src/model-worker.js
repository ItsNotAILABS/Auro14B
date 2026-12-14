import {modelPolicy} from './runtime-policy.js';
import {env,pipeline,TextStreamer} from '@huggingface/transformers';
env.useBrowserCache=true;
env.allowLocalModels=true;
env.allowRemoteModels=false;
env.localModelPath='/models/';
env.backends.onnx.wasm.wasmPaths='/wasm/';
env.backends.onnx.wasm.numThreads=1;
let current=null,busy=false;
const send=(id,type,data={})=>self.postMessage({id,type,...data});
async function release(){if(current){const old=current;current=null;await old.pipe.dispose()}}
self.onmessage=async({data:d})=>{
 const {id,action}=d;
 if(busy){send(id,'error',{error:'Worker busy'});return}
 busy=true;
 try{
 if(action==='unload'){await release();send(id,'done');return}
 if(action==='load'){
 await release();
 const {model,dtype,backend,download,local,mobile}=d;
 if(!/^[\w-]+(?:\/[\w.-]+)?$/.test(model)||!['q4','q8','fp32'].includes(dtype)||!['auto','webgpu','wasm'].includes(backend))throw Error('Invalid model settings');
 const policy=modelPolicy({local,download:false,backend,mobile,gpu:!!navigator.gpu});
 env.allowRemoteModels=policy.allowRemoteModels;env.allowLocalModels=policy.allowLocalModels;
 const devices=mobile&&backend==='auto'?policy.devices.slice(0,1):policy.devices;
 let last;
 for(const device of devices){
  try{const t=performance.now();send(id,'phase',{phase:'initializing',device});
   const pipe=await pipeline('text-generation',model,{device,dtype,local_files_only:policy.local_files_only,progress_callback:p=>send(id,'progress',{progress:p})});
   try{send(id,'phase',{phase:'checking',device});send(id,'notice',{notice:'Checking local generation…'});const prompt=pipe.tokenizer.apply_chat_template([{role:'user',content:'Hello'}],{tokenize:false,add_generation_prompt:true});const result=await pipe(prompt,{max_new_tokens:1,do_sample:false,return_full_text:false});if(typeof result?.[0]?.generated_text!=='string')throw Error('Local generation self-check failed');}catch(e){await pipe.dispose();throw e}
   current={pipe,model,dtype,device,loadMs:performance.now()-t,local:!!local,selfCheck:true,mobile:!!mobile};break;
  }catch(e){last=e;send(id,'notice',{notice:device+' load failed: '+e.message})}
 }
 if(!current){if(policy.local_files_only&&/not found locally|local_files_only|missing/i.test(String(last)))throw Error('This model or precision is not fully cached. Choose Download & load once while online. Existing complete files are reused.');throw last||Error('No backend available')}
 const {pipe,...info}=current;send(id,'done',{info});return;
 }
 if(!current)throw Error('Load a model first');
 if(action==='generate'){
 const {pipe,...info}=current;
 let messages=d.messages.slice();
 const n=Math.max(1,Math.min(768,Number(d.maxTokens)||64));
 const budget=current.mobile?1536:4096;
 const format=()=>pipe.tokenizer.apply_chat_template(messages,{tokenize:false,add_generation_prompt:true});
 let formatted=format(),encoded=pipe.tokenizer.encode(formatted,{add_special_tokens:false}),dropped=0;
 while(encoded.length>budget&&messages.length>2){messages=messages.slice(2);dropped+=2;formatted=format();encoded=pipe.tokenizer.encode(formatted,{add_special_tokens:false})}
 if(encoded.length>budget)throw Error('Message and attached excerpts exceed the device context budget. Shorten the latest message.');
 let generated=0,first=null;
 send(id,'phase',{phase:'generating',device:current.device});
 const start=performance.now();
 const streamer=new TextStreamer(pipe.tokenizer,{skip_prompt:true,skip_special_tokens:true,callback_function:t=>send(id,'chunk',{text:t}),token_callback_function:ids=>{if(first===null)first=performance.now()-start;generated+=ids.length}});
 const result=await pipe(formatted,{max_new_tokens:n,do_sample:false,return_full_text:false,streamer});
 const text=result[0]?.generated_text;
 if(typeof text!=='string')throw Error('Unexpected generation result');
 const elapsed=performance.now()-start;
 send(id,'done',{text,info:{...info,inputTokens:encoded.length,droppedMessages:dropped,elapsedMs:elapsed,firstTokenMs:first,generatedTokens:generated,tokensPerSecond:generated*1000/Math.max(1,elapsed)}});return;
 }
 throw Error('Unknown action');
 }catch(e){send(id,'error',{error:String(e?.message||e)})}
 finally{busy=false;env.allowRemoteModels=false;env.allowLocalModels=true}
};