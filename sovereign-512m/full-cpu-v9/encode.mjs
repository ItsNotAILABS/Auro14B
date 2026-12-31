import {Tokenizer,SYSTEM} from './runtime.mjs'
import {readFileSync as read} from 'node:fs'
const t=new Tokenizer(JSON.parse(read('tokenizer.json'))),counts={}
for(const line of read('source.jsonl','utf8').trim().split('\n')){
 const [s,d,k,a,q,h]=JSON.parse(line)
 if((counts[s+d]??0)>=(s==='train'?500:4))continue
 const prefix=q?[1,3,...t.encode(SYSTEM),4,...t.encode(q),5]:[1]
 const ids=[...prefix,...t.encode(a),2]
 if(ids.length>256&&q||ids.length<17)continue
 counts[s+d]=(counts[s+d]??0)+1
 console.log(JSON.stringify({s,d,h,ids:ids.slice(0,257),mask:prefix.length-1}))
}
