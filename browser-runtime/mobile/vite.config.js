import {defineConfig} from 'vite';
import {cpSync,mkdirSync,readdirSync} from 'node:fs';
import {createRequire} from 'node:module';
import {dirname,join} from 'node:path';
const require=createRequire(import.meta.url);
export default defineConfig({plugins:[{name:'local-onnx-runtime',buildStart(){
const base=dirname(require.resolve('onnxruntime-web/package.json'));const dir=join(base,'dist');mkdirSync('public/wasm',{recursive:true});for(const name of readdirSync(dir)){if(/^ort-wasm.*\.(wasm|mjs)$/.test(name))cpSync(join(dir,name),join('public/wasm',name))}
}}]});