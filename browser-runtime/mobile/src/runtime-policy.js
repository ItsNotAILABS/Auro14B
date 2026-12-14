export function modelPolicy({local=false,download=false,backend='auto',mobile=false,gpu=false}={}){
 if(!['auto','wasm','webgpu'].includes(backend))throw Error('Invalid backend');
 const cachedOnly=local||!download;
 return {allowLocalModels:cachedOnly,allowRemoteModels:!cachedOnly,local_files_only:cachedOnly,devices:backend==='auto'?(gpu?(mobile?['wasm','webgpu']:['webgpu','wasm']):['wasm']):[backend]};
}
export function classifyDevice({width=1024,touch=false,coarse=false,standalone=false,ua=''}={}){
 const mobile=/iPhone|iPad|iPod|Android/i.test(ua)||(touch&&coarse);
 return {mobile,compact:width<1000||mobile&&width<1200,standalone};
}

export const SAFE_MODEL='onnx-community/SmolLM2-135M-Instruct-ONNX';
export const MODEL_CACHE='transformers-cache';
export const MODEL_FILES={q4:'onnx/model_q4.onnx',q8:'onnx/model_quantized.onnx',fp32:'onnx/model.onnx'};
export function modelFiles(model,dtype){
 if(!/^[-\w.]+\/[-\w.]+$/.test(model)||model.includes('..')||!MODEL_FILES[dtype])throw Error('Invalid model package');
 return ['config.json','tokenizer.json','tokenizer_config.json','generation_config.json',MODEL_FILES[dtype]].map((file,i)=>({file,optional:i===3,url:'https://huggingface.co/'+model+'/resolve/main/'+file}));
}
// Stream directly to the library's existing persistent cache before creating an ONNX session.
export async function installModel({model,dtype,cache,fetcher=fetch,progress=()=>{},allowNetwork=true}){
 const files=modelFiles(model,dtype),receipt=[];
 for(const {file,url,optional} of files){
  let hit=await cache.match(url);
  if(hit&&hit.status===200){void hit.body?.cancel().catch(()=>{});receipt.push({file,cached:true});progress({status:'saved',file,progress:100});continue}
  if(!allowNetwork){if(optional)continue;throw Error('Not installed: '+file)}
  const response=await fetcher(url,{credentials:'omit'});
  if(optional&&response.status===404)continue;
  if(response.status!==200||!response.body)throw Error('Download HTTP '+response.status+': '+file);
  if((response.headers.get('content-type')||'').includes('text/html'))throw Error('Unexpected HTML: '+file);
  const total=Number(response.headers.get('content-length'))||0;let loaded=0,last=0;
  const stream=response.body.pipeThrough(new TransformStream({transform(chunk,controller){loaded+=chunk.byteLength;controller.enqueue(chunk);if(loaded-last>=1048576){last=loaded;progress({status:'downloading',file,loaded,total,progress:total?loaded/total*100:undefined})}},flush(){if(!loaded)throw Error('Empty download: '+file);if(total&&loaded!==total&&!response.headers.get('content-encoding'))throw Error('Incomplete download: '+file)}}));
  const headers=new Headers(response.headers);headers.delete('content-encoding');if(response.headers.get('content-encoding')||!total)headers.delete('content-length');
  await cache.put(url,new Response(stream,{headers,status:200}));
  hit=await cache.match(url);if(!hit)throw Error('Persistent storage did not retain '+file);void hit.body?.cancel().catch(()=>{});
  receipt.push({file,bytes:loaded,cached:false});progress({status:'saved',file,loaded,total:loaded,progress:100});
 }
 return {model,dtype,files:receipt,stage:'installed'};
}
export function recoverPhase(record){
 if(!record)return 'idle';
 if(['initializing','checking','generating'].includes(record.phase))return 'interrupted';
 if(record.phase==='downloading')return 'resume-download';
 return 'inactive';
}
