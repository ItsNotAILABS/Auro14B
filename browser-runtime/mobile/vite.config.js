import {defineConfig} from 'vite';
import {cpSync,mkdirSync,readdirSync,writeFileSync,readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {dirname,join,resolve} from 'node:path';
const require=createRequire(import.meta.url);
export default defineConfig({plugins:[{name:'local-onnx-runtime',buildStart(){
const runtimeRequire=createRequire(require.resolve('@huggingface/transformers'));
const dir=dirname(runtimeRequire.resolve('onnxruntime-web'));
mkdirSync('public/wasm',{recursive:true});
const names=readdirSync(dir).filter(n=>/^ort-wasm.*\.(wasm|mjs)$/.test(n));
if(!names.some(n=>n.endsWith('.wasm')))throw Error('ONNX WASM binaries not found: '+dir);
for(const name of names)cpSync(join(dir,name),join('public/wasm',name))
},async closeBundle(){
const dist=resolve('dist');
const sharp=createRequire(require.resolve('@huggingface/transformers'))('sharp');
const icon=readFileSync(join(dist,'icon.svg'));
await Promise.all([192,512].map(size=>sharp(icon).resize(size,size).png().toFile(join(dist,'icon-'+size+'.png'))));
const assets=readdirSync(join(dist,'assets')).map(n=>'/assets/'+n);
const wasm=readdirSync(join(dist,'wasm')).filter(n=>/^ort-wasm.*\.(wasm|mjs)$/.test(n)).map(n=>'/wasm/'+n);
const sw=join(dist,'sw.js');
const release=createHash('sha256').update(readFileSync(join(dist,'index.html'))).update(readFileSync(sw)).digest('hex').slice(0,16);
writeFileSync(sw,readFileSync(sw,'utf8').replace('__AURO_RELEASE__',release).replace('/* PRECACHE */ []',JSON.stringify(['/', '/manifest.webmanifest','/icon.svg','/icon-192.png','/icon-512.png',...assets,...wasm])));
}}]});