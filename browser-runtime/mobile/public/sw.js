const RELEASE='__AURO_RELEASE__',SHELL='auro-shell-'+RELEASE,IMPORTS='auro-import-v1';
const PRECACHE=/* PRECACHE */ [];
self.addEventListener('install',e=>e.waitUntil((async()=>{const c=await caches.open(SHELL);await c.addAll(PRECACHE.map(path=>new Request(path,{cache:'reload'})));await self.skipWaiting()})()));
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
 const u=new URL(e.request.url);
 if(e.request.method!=='GET'||u.origin!==self.location.origin)return;
 if(u.pathname.startsWith('/models/')){
 e.respondWith(caches.open(IMPORTS).then(c=>c.match(e.request)).then(r=>r||new Response('Local file missing',{status:404})));return;
 }
 if(e.request.mode==='navigate'){
 e.respondWith((async()=>{const c=await caches.open(SHELL);try{const r=await fetch(e.request,{cache:'no-store'});if(r.ok&&r.headers.get('content-type')?.includes('text/html'))return r;if(r.status<500)return r}catch{}return await c.match('/')||Response.error()})());return;
 }
 if(u.pathname.startsWith('/assets/')||u.pathname.startsWith('/wasm/')||u.pathname==='/manifest.webmanifest'||u.pathname==='/icon.svg'){
 e.respondWith((async()=>{const c=await caches.open(SHELL);const cached=await c.match(e.request);if(cached)return cached;try{const r=await fetch(e.request,{cache:'no-cache'});if(r.ok)await c.put(e.request,r.clone());return r}catch{return Response.error()}})());
 }
});