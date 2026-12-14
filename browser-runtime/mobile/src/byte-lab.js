export function bitPlanes(data){
 const out=new Uint8Array(data.length),n=data.length-data.length%8;
 for(let i=0;i<n;i+=8)for(let j=0;j<8;j++)for(let k=0;k<8;k++)out[i+j]|=((data[i+k]>>j)&1)<<k;
 out.set(data.subarray(n),n);return out;
}
export async function inspectFile(file){
 const bytes=new Uint8Array(await file.slice(0,1024*1024).arrayBuffer());
 if(!bytes.length)throw Error('Empty sample');
 const transformed=bitPlanes(bytes),restored=bitPlanes(transformed);
 const counts=new Uint32Array(256);for(const x of bytes)counts[x]++;
 const entropy=-Array.from(counts).filter(Boolean).reduce((s,c)=>{const p=c/bytes.length;return s+p*Math.log2(p)},0);
 async function compressed(x){return (await new Response(new Blob([x]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer()).byteLength}
 return {file:file.name,fileBytes:file.size,sampleBytes:bytes.length,scope:'prefix, not tensor-aware',entropyBitsPerByte:entropy,roundtrip:bytes.every((x,i)=>x===restored[i]),gzipBytes:await compressed(bytes),bitPlaneGzipBytes:await compressed(transformed),runtimeImprovementClaim:false};
}