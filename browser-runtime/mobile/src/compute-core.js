// Render a local compute sculpture. Geometry is illustrative, not neural activations.
export function project(x,y,z,w,h,angle){
 const c=Math.cos(angle),s=Math.sin(angle),a=x*c-z*s,b=x*s+z*c;
 const depth=4+b,scale=Math.min(w,h)*1.25/depth;
 return {x:w*.5+a*scale,y:h*.5+y*scale,depth};
}
export function paint(ctx,w,h,time,mode='idle'){
 ctx.clearRect(0,0,w,h);ctx.fillStyle='#080c15';ctx.fillRect(0,0,w,h);
 const glow=ctx.createRadialGradient(w*.5,h*.5,0,w*.5,h*.5,Math.max(w,h)*.65);
 glow.addColorStop(0,mode==='running'?'#183d48':'#17243f');glow.addColorStop(.55,'#0d1525');glow.addColorStop(1,'#080c15');ctx.fillStyle=glow;ctx.fillRect(0,0,w,h);
 const unit=Math.min(w,h),angle=time*.00022,accent=mode==='running'?'#baff91':'#75e6ff';
 ctx.strokeStyle='#24405b';ctx.lineWidth=Math.max(1,unit/800);
 for(let j=-5;j<=5;j++){ctx.beginPath();for(let i=0;i<=50;i++){const x=-2.5+i*.1,z=j*.48,p=project(x,1.45,z,w,h,angle*.3);i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y)}ctx.stroke()}
 const rings=7,steps=96;
 for(let r=0;r<rings;r++){
  const radius=.48+r*.12;
  ctx.beginPath();
  for(let i=0;i<=steps;i++){const t=i/steps*Math.PI*2,tilt=r*.61,rx=radius*Math.cos(t),ry=radius*Math.sin(t),p=project(rx,ry*Math.cos(tilt),ry*Math.sin(tilt),w,h,angle+r*.16);i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y)}
  ctx.strokeStyle=r%2?accent:'#8177ff';ctx.globalAlpha=.36+r*.06;ctx.lineWidth=Math.max(1,unit/650);ctx.stroke();
 }
 ctx.globalAlpha=1;
 for(let i=0;i<180;i++){const y=1-2*(i+.5)/180,phi=i*2.399963,rad=Math.sqrt(1-y*y),p=project(rad*Math.cos(phi)*.77,y*.77,rad*Math.sin(phi)*.77,w,h,angle);ctx.fillStyle=i%7===0?'#d2ff9b':accent;ctx.globalAlpha=.35+Math.max(0,4.8-p.depth)*.25;ctx.beginPath();ctx.arc(p.x,p.y,Math.max(1,unit*.0024*(4/p.depth)),0,Math.PI*2);ctx.fill()}
 ctx.globalAlpha=1;
 ctx.strokeStyle='#38546e';ctx.lineWidth=Math.max(1,unit/900);const m=unit*.045,l=unit*.065;
 for(const [x,y,dx,dy] of [[m,m,1,1],[w-m,m,-1,1],[m,h-m,1,-1],[w-m,h-m,-1,-1]]){ctx.beginPath();ctx.moveTo(x+dx*l,y);ctx.lineTo(x,y);ctx.lineTo(x,y+dy*l);ctx.stroke()}
}
export function mountCore(host){
 const canvas=document.createElement('canvas');canvas.setAttribute('aria-hidden','true');host.prepend(canvas);
 const ctx=canvas.getContext('2d',{alpha:false});if(!ctx){canvas.remove();return null}
 const reduced=matchMedia('(prefers-reduced-motion: reduce)');let mode='idle',raf=0,visible=true,paused=false;
 function draw(t){if(!visible||document.hidden)return;const rect=host.getBoundingClientRect();if(!rect.width||!rect.height)return;const dpr=Math.min(devicePixelRatio||1,2),w=Math.round(rect.width*dpr),h=Math.round(rect.height*dpr);if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}paint(ctx,w,h,reduced.matches||paused||mode==='running'?0:t,mode);if(!reduced.matches&&!paused&&mode!=='running')raf=requestAnimationFrame(draw)}
 function restart(){cancelAnimationFrame(raf);raf=requestAnimationFrame(draw)}
 const observer=new IntersectionObserver(([e])=>{visible=e.isIntersecting;restart()});observer.observe(host);
 const resize=new ResizeObserver(restart);resize.observe(host);document.addEventListener('visibilitychange',restart);reduced.addEventListener('change',restart);restart();
 return {setMode(m){mode=m;restart()},toggle(){paused=!paused;restart();return paused},capture(){const image=document.createElement('canvas');image.width=3840;image.height=2160;const c=image.getContext('2d');paint(c,3840,2160,0,mode);c.fillStyle='#e7f5ff';c.font='48px sans-serif';c.fillText('AURO / COMPUTE SCULPTURE',110,120);c.font='26px sans-serif';c.fillText('ILLUSTRATIVE GEOMETRY • '+mode.toUpperCase(),110,170);return new Promise((resolve,reject)=>image.toBlob(b=>b?resolve(b):reject(Error('PNG encoding failed')),'image/png'))}};
}