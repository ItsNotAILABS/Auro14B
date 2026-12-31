import {Tokenizer,SYSTEM} from './runtime.mjs'
import {readFileSync as read} from 'node:fs'
const t=new Tokenizer(JSON.parse(read('tokenizer.json')))
console.log(JSON.stringify([1,3,...t.encode(SYSTEM),4,...t.encode(read(0,'utf8')),5]))
