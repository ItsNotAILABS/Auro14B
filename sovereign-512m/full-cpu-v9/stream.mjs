import {createReadStream,readFileSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {Tokenizer} from './runtime.mjs'
import {createHash} from 'node:crypto'
import {once} from 'node:events'
const t=new Tokenizer(JSON.parse(readFileSync('tokenizer.json')))
const langs=['en','es','pt','fr']
const files=langs.map(l=>createInterface({input:createReadStream(l+'.bank'),crlfDelay:Infinity})[Symbol.asyncIterator]())
const start=Number(process.argv[2]),end=Number(process.argv[3])
if(!Number.isSafeInteger(start)||!Number.isSafeInteger(end)||start<0||start>=end||end>2200000)throw Error('Bad range')
for(let i=0;i<end;i++){
 const {value,done}=await files[i%4].next()
 if(done)throw Error('Truncated source')
 if(i<start)continue
 const [page,text]=value.split('\t')
 const ids=[1,...t.encode(text),2].slice(0,257)
 const h=createHash('sha256').update(text).digest('hex')
 if(!process.stdout.write(JSON.stringify({i,page,h,d:langs[i%4],ids})+'\n'))await once(process.stdout,'drain')
}
