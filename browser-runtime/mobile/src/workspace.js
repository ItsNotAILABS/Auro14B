export const MAX_WORKSPACES=32,MAX_NOTES=64,MAX_RECEIPTS=100;
const clean=(x,n)=>typeof x==='string'?x.slice(0,n):'';
export function normalize(raw){
 const r=raw&&typeof raw==='object'?raw:{};
 const workspaces=(Array.isArray(r.workspaces)?r.workspaces:[]).filter(w=>w&&typeof w.id==='string').slice(0,MAX_WORKSPACES).map(w=>({id:clean(w.id,80),name:clean(w.name,80)||'Untitled',messages:(Array.isArray(w.messages)?w.messages:[]).filter(m=>m&&['user','assistant'].includes(m.role)&&typeof m.content==='string').slice(-80).map(m=>({role:m.role,content:clean(m.content,32000)})),notes:(Array.isArray(w.notes)?w.notes:[]).filter(n=>n&&typeof n.id==='string').slice(0,MAX_NOTES).map(n=>({id:clean(n.id,80),name:clean(n.name,180),text:clean(n.text,40000)}))}));
 return {schema:'auro.workspace.v1',active:workspaces.some(w=>w.id===r.active)?r.active:workspaces[0]?.id??null,workspaces,receipts:(Array.isArray(r.receipts)?r.receipts:[]).filter(x=>x&&typeof x==='object'&&typeof x.schema==='string').slice(-MAX_RECEIPTS)};
}
export function addWorkspace(state,id,name){if(state.workspaces.length>=MAX_WORKSPACES)throw Error('Workspace limit reached');if(state.workspaces.some(w=>w.id===id))throw Error('Duplicate workspace');return {...state,active:id,workspaces:[...state.workspaces,{id,name:clean(name,80)||'New workspace',messages:[],notes:[]}]}}
export function updateWorkspace(state,id,change){if(!state.workspaces.some(w=>w.id===id))throw Error('Workspace missing');return normalize({...state,workspaces:state.workspaces.map(w=>w.id===id?{...w,...change,id}:w)})}
export function deleteWorkspace(state,id){return normalize({...state,workspaces:state.workspaces.filter(w=>w.id!==id)})}
export function retrieve(notes,query,budget=1200){
 const words=new Set((query.toLowerCase().match(/[\p{L}\p{N}_-]{3,}/gu)||[]).slice(0,64));
 if(!words.size)return [];
 const candidates=[];
 for(const note of notes)for(let i=0;i<note.text.length;i+=600){const text=note.text.slice(i,i+600),lower=text.toLowerCase();const score=[...words].reduce((a,w)=>a+Number(lower.includes(w)),0);if(score)candidates.push({name:note.name,offset:i,text,score})}
 candidates.sort((a,b)=>b.score-a.score||a.offset-b.offset);
 const out=[];let used=0;for(const c of candidates){const size=c.text.length+c.name.length+30;if(used+size>budget)continue;out.push(c);used+=size}return out;
}
export function appendReceipt(state,receipt){return normalize({...state,receipts:[...state.receipts,receipt]})}
