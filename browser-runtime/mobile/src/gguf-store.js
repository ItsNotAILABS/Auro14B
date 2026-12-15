export const GGUF_DEFAULT='gguf-smollm2-135m-q4';
export const GGUF_MODELS=Object.freeze({
 [GGUF_DEFAULT]:{name:'SmolLM2 135M · GGUF Q4_K_M',url:'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf',bytes:105000000},
 'gguf-smollm2-360m-q4':{name:'SmolLM2 360M · GGUF Q4_K_M',url:'https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf'}
});
export const isGGUF=id=>typeof id==='string'&&(Object.hasOwn(GGUF_MODELS,id)||/^gguf-local-[a-f0-9-]{36}$/.test(id));
export async function validateGGUF(file){
 if(!file||file.size<24)throw Error('Incomplete GGUF file');
 const bytes=new Uint8Array(await file.slice(0,24).arrayBuffer()),view=new DataView(bytes.buffer);
 if(String.fromCharCode(...bytes.slice(0,4))!=='GGUF'||![2,3].includes(view.getUint32(4,true)))throw Error('Invalid GGUF header or unsupported version');
 if(view.getBigUint64(8,true)===0n)throw Error('GGUF contains no tensors');
 return {bytes:file.size,version:view.getUint32(4,true),tensors:view.getBigUint64(8,true).toString()};
}
async function directory(){if(!navigator.storage?.getDirectory)throw Error('Local model storage requires OPFS. Open AURO in Safari or a supported browser.');return (await navigator.storage.getDirectory()).getDirectoryHandle('auro-gguf-v1',{create:true})}
function validId(id){if(!isGGUF(id))throw Error('Unknown GGUF model');return id+'.gguf'}
export async function installedGGUF(id){
 const dir=await directory();
 const file=await (await dir.getFileHandle(validId(id))).getFile();
 await validateGGUF(file);return file;
}
async function store(id,source,{total=0,progress=()=>{}}={}){
 const dir=await directory(),name=validId(id);
 // No incomplete download is published under the final name by the writable stream.
 const handle=await dir.getFileHandle(name,{create:true});
 const writer=await handle.createWritable({keepExistingData:false});
 let loaded=0,last=0,head=new Uint8Array(24),headCount=0;
 const reader=source.getReader();
 try{
 while(true){const {done,value}=await reader.read();if(done)break;
 if(headCount<24){const n=Math.min(24-headCount,value.length);head.set(value.subarray(0,n),headCount);headCount+=n}
 await writer.write(value);loaded+=value.byteLength;
 if(loaded-last>=1048576){last=loaded;progress({status:'Downloading GGUF',file:name,loaded,total,progress:total?loaded/total*100:undefined})}
 }
 if(headCount!==24||String.fromCharCode(...head.slice(0,4))!=='GGUF')throw Error('Response is not a GGUF model');
 if(total&&loaded!==total)throw Error('Incomplete GGUF download');
 const v=new DataView(head.buffer);if(![2,3].includes(v.getUint32(4,true))||v.getBigUint64(8,true)===0n)throw Error('Unsupported GGUF header');
 await writer.close();
 }catch(e){try{await writer.abort()}catch{};try{await reader.cancel()}catch{};throw e}finally{reader.releaseLock()}
 const file=await installedGGUF(id);if(file.size!==loaded)throw Error('Persisted GGUF length mismatch');
 progress({status:'Installed',file:name,loaded,total:loaded,progress:100});return file;
}
export async function installGGUF(id,{download=false,progress}={}){
 try{return await installedGGUF(id)}catch(e){if(!download)throw Error('GGUF not installed. Download or import the model first.');}
 const model=GGUF_MODELS[id];if(!model)throw Error('Import this GGUF from Files');
 const res=await fetch(model.url,{credentials:'omit'});if(!res.ok||!res.body)throw Error('Model download HTTP '+res.status+'. You can also import the GGUF from Files.');
 const total=res.headers.get('content-encoding')?0:Number(res.headers.get('content-length'))||0;
 return store(id,res.body,{total,progress});
}
export async function importGGUF(file,progress){
 await validateGGUF(file);
 const id='gguf-local-'+crypto.randomUUID();
 await store(id,file.stream(),{total:file.size,progress});return {id,name:file.name,bytes:file.size};
}
