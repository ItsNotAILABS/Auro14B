import {SIMD_BASE64} from './simd-bytes.mjs';
export async function createSIMD(parameters){
 const bytes=Uint8Array.from(atob(SIMD_BASE64),x=>x.charCodeAt(0)),{instance}=await WebAssembly.instantiate(bytes);
 const mem=instance.exports.memory,capacity=parameters*4,scratch=(capacity+63)&~63,out=scratch+18432,total=out+18432;
 mem.grow(Math.ceil(total/65536)-mem.buffer.byteLength/65536);
 let offset=0;const buffer=mem.buffer;
 return {
  allocate(n){if(offset+n*4>capacity)throw Error('WASM tensor capacity exceeded');const v=new Float32Array(buffer,offset,n);offset+=n*4;return v},
  mat(w,x,rows){if(w.buffer!==buffer||x.length%16||x.length>4608||rows>4608||w.length!==rows*x.length)throw Error('Invalid SIMD matvec shape');new Float32Array(buffer,scratch,x.length).set(x);instance.exports.matvec(w.byteOffset,scratch,out,x.length,rows);return new Float32Array(buffer,out,rows).slice()}
 }
}
