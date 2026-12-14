const MAX_THREADS=100;
const cleanMessages=rows=>(Array.isArray(rows)?rows:[]).filter(m=>m&&['user','assistant'].includes(m.role)&&typeof m.content==='string').slice(-80).map(m=>({role:m.role,content:m.content.slice(0,32000)}));
export function titleFor(messages){return (messages.find(m=>m.role==='user')?.content||'New chat').replace(/\s+/g,' ').trim().slice(0,72)||'New chat'}
export function normalizeChats(w){
 const seen=new Set();const chats=(Array.isArray(w.chats)?w.chats:[]).filter(c=>c&&typeof c.id==='string'&&c.id&&!seen.has(c.id)&&seen.add(c.id)).slice(0,MAX_THREADS).map(c=>({id:c.id.slice(0,80),messages:cleanMessages(c.messages),updatedAt:typeof c.updatedAt==='string'?c.updatedAt:'',title:typeof c.title==='string'?c.title.slice(0,100):''}));
 if(!chats.length){const messages=cleanMessages(w.messages);chats.push({id:'legacy',messages,updatedAt:'',title:''})}
 const activeChat=chats.some(c=>c.id===w.activeChat)?w.activeChat:chats[0].id;
 return {chats,activeChat,messages:chats.find(c=>c.id===activeChat).messages};
}
export function newChat(w,id){const n=normalizeChats(w);const current=n.chats.find(c=>c.id===n.activeChat);if(!current.messages.length&&!current.title)return n;if(n.chats.length>=MAX_THREADS)throw Error('Conversation limit reached. Delete an old chat first.');if(n.chats.some(c=>c.id===id))throw Error('Duplicate conversation');return normalizeChats({...n,activeChat:id,chats:[{id,messages:[],title:'',updatedAt:new Date().toISOString()},...n.chats]})}
export function selectChat(w,id){const n=normalizeChats(w);if(!n.chats.some(c=>c.id===id))throw Error('Conversation not found');return normalizeChats({...n,activeChat:id})}
export function saveChat(w,messages){const n=normalizeChats(w);return normalizeChats({...n,chats:n.chats.map(c=>c.id===n.activeChat?{...c,messages,updatedAt:new Date().toISOString()}:c)})}
export function removeChat(w,id){const n=normalizeChats(w);return normalizeChats({...n,messages:[],chats:n.chats.filter(c=>c.id!==id)})}
export function renameChat(w,id,title){const n=normalizeChats(w);return normalizeChats({...n,chats:n.chats.map(c=>c.id===id?{...c,title:String(title).trim().slice(0,100)}:c)})}
export function searchChats(w,q=''){const n=normalizeChats(w),needle=q.trim().toLowerCase();return n.chats.filter(c=>!needle||[c.title,titleFor(c.messages),...c.messages.map(m=>m.content)].join(' ').toLowerCase().includes(needle)).sort((a,b)=>b.updatedAt.localeCompare(a.updatedAt))}
