export function modelPolicy({local=false,download=false,backend='auto',mobile=false,gpu=false}={}){
 if(!['auto','wasm','webgpu'].includes(backend))throw Error('Invalid backend');
 const cachedOnly=local||!download;
 return {allowLocalModels:cachedOnly,allowRemoteModels:!cachedOnly,local_files_only:cachedOnly,devices:backend==='auto'?(gpu?(mobile?['wasm','webgpu']:['webgpu','wasm']):['wasm']):[backend]};
}
export function classifyDevice({width=1024,touch=false,coarse=false,standalone=false,ua=''}={}){
 const mobile=/iPhone|iPad|iPod|Android/i.test(ua)||(touch&&coarse);
 return {mobile,compact:width<1000||mobile&&width<1200,standalone};
}
