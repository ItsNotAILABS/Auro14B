import {loadArchive,loadArtifact,sha256} from './runtime.mjs';
let model=null,busy=false;
self.onmessage=async ({data:m})=>{
 if(busy){self.postMessage({type:'error',message:'Worker busy'});return}busy=true;
 try {
  if(m.type==='load'){model=null;model=m.files?await loadArchive(m.files,m.layout):await loadArtifact(m.buffer,m.release);self.postMessage({type:'loaded',model:model.release});}
  else if(m.type==='generate'){
   if(!model)throw Error('Import verified weights first');
   const ids=model.prompt(m.question,m.history,m.evidence||'');
   const result=await model.generate(ids,m.maxTokens,(text,count)=>self.postMessage({type:'token',text,count}));
   const te=new TextEncoder();self.postMessage({type:'done',result:{...result,question_sha256:await sha256(te.encode(m.question)),answer_sha256:await sha256(te.encode(result.answer)),local_evidence_sha256:m.evidence?await sha256(te.encode(m.evidence)):null,network_used:false,tool_executed:false}});
  }else throw Error('Unknown event')
 } catch(e){self.postMessage({type:'error',message:String(e.message||e)})}finally{busy=false}
}
