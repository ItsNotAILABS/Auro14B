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
 const policy=modelPolicy({local,download,backend,mobile,gpu:!!navigator.gpu});
 env.allowRemoteModels=policy.allowRemoteModels;env.allowLocalModels=policy.allowLocalModels;
 const devices=policy.devices;
 let last;
 for(const device of devices){
  try{const t=performance.now();
   const pipe=await pipeline('text-generation',model,{device,dtype,local_files_only:policy.local_files_only,progress_callback:p=>send(id,'progress',{progress:p})});
   current={pipe,model,dtype,device,loadMs:performance.now()-t,local:!!local};break;
  }catch(e){last=e;send(id,'notice',{notice:device+' load failed: '+e.message})}
 }
 if(!current){if(policy.local_files_only&&/not found locally|local_files_only|missing/i.test(String(last)))throw Error('This model or precision is not fully cached. Choose Download & load once while online. Existing complete files are reused.');throw last||Error('No backend available')}
 const {pipe,...info}=current;send(id,'done',{info});return;
 }
 if(!current)throw Error('Load a model first');
 if(action==='generate'){
 const {pipe,...info}=current;
 const messages=d.messages;
 const n=Math.max(1,Math.min(768,Number(d.maxTokens)||64));
 const formatted=pipe.tokenizer.apply_chat_template(messages,{tokenize:false,add_generation_prompt:true});
 const encoded=pipe.tokenizer.encode(formatted,{add_special_tokens:false});
 if(encoded.length>1024)throw Error('Context exceeds mobile safety limit (1024 input tokens). Start a new chat.');
 let generated=0,first=null;
 const start=performance.now();
 const streamer=new TextStreamer(pipe.tokenizer,{skip_prompt:true,skip_special_tokens:true,callback_function:t=>send(id,'chunk',{text:t}),token_callback_function:ids=>{if(first===null)first=performance.now()-start;generated+=ids.length}});
 const result=await pipe(formatted,{max_new_tokens:n,do_sample:false,return_full_text:false,streamer});
 const text=result[0]?.generated_text;
 if(typeof text!=='string')throw Error('Unexpected generation result');
 const elapsed=performance.now()-start;
 send(id,'done',{text,info:{...info,inputTokens:encoded.length,elapsedMs:elapsed,firstTokenMs:first,generatedTokens:generated,tokensPerSecond:generated*1000/Math.max(1,elapsed)}});return;
 }
 throw Error('Unknown action');
 }catch(e){send(id,'error',{error:String(e?.message||e)})}
 finally{busy=false;env.allowRemoteModels=false;env.allowLocalModels=true}
};