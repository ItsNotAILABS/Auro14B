export function normalizeTrials(rows){
 return rows.map((r,i)=>({trial:i+1,tps:Number(r.tokensPerSecond),ms:Number(r.elapsedMs)})).filter(r=>Number.isFinite(r.tps)&&r.tps>=0&&Number.isFinite(r.ms)&&r.ms>0);
}
export function renderBenchmark(container,rows){
 const data=normalizeTrials(rows);if(!data.length)return;
 const figure=document.createElement('figure');figure.className='benchmark-figure';
 const title=document.createElement('figcaption');title.textContent='Measured generation throughput / tokens per second';figure.append(title);
 const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 480 180');svg.setAttribute('role','img');svg.setAttribute('aria-label',data.map(r=>'Trial '+r.trial+': '+r.tps.toFixed(2)+' tokens per second').join('; '));
 const max=Math.max(1,...data.map(r=>r.tps));
 function element(tag,attrs,text){const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));if(text)e.textContent=text;svg.append(e)}
 for(let i=0;i<=4;i++){const y=142-i*29;element('line',{x1:42,x2:466,y1:y,y2:y,stroke:'#2d3a51'});element('text',{x:36,y:y+4,'text-anchor':'end',fill:'#a5b7cb','font-size':10},(max*i/4).toFixed(1))}
 const slot=420/data.length;
 for(const [i,r] of data.entries()){const x=44+i*slot+slot*.22,w=slot*.56,h=116*r.tps/max;element('rect',{x,y:142-h,width:w,height:h,rx:5,fill:'#87f4dc'});element('text',{x:x+w/2,y:Math.max(15,136-h),'text-anchor':'middle',fill:'#eaf2fa','font-size':12},r.tps.toFixed(2));element('text',{x:x+w/2,y:163,'text-anchor':'middle',fill:'#a5b7cb','font-size':11},'Trial '+r.trial)}
 figure.append(svg);container.prepend(figure);
}
