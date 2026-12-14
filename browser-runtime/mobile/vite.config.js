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
},closeBundle(){
const dist=resolve('dist'),assets=readdirSync(join(dist,'assets')).map(n=>'/assets/'+n);
const sw=join(dist,'sw.js');
const release=createHash('sha256').update(readFileSync(join(dist,'index.html'))).update(readFileSync(sw)).digest('hex').slice(0,16);
writeFileSync(sw,readFileSync(sw,'utf8').replace('__AURO_RELEASE__',release).replace('/* PRECACHE */ []',JSON.stringify(['/', '/manifest.webmanifest','/icon.svg',...assets])));
}}]});