const SHELL='auro-shell-v1',IMPORTS='auro-import-v1';
const PRECACHE=/* PRECACHE */ [];
self.addEventListener('install',e=>e.waitUntil((async()=>{await (await caches.open(SHELL)).addAll(PRECACHE);await self.skipWaiting()})()));
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
 const u=new URL(e.request.url);
 if(e.request.method!=='GET'||u.origin!==self.location.origin)return;
 if(u.pathname.startsWith('/models/')){
 e.respondWith(caches.open(IMPORTS).then(c=>c.match(e.request)).then(r=>r||new Response('Local file missing',{status:404})));return
 }
 if(e.request.mode==='navigate'||u.pathname.startsWith('/assets/')||u.pathname.startsWith('/wasm/')||u.pathname==='/manifest.webmanifest'||u.pathname==='/icon.svg'){
 e.respondWith((async()=>{const c=await caches.open(SHELL);try{const r=await fetch(e.request);if(r.ok)await c.put(e.request,r.clone());return r}catch(err){return await c.match(e.request)||(e.request.mode==='navigate'?await c.match('/'):null)||Response.error()}})());
 }
});