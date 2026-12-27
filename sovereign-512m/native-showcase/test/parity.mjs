import {readFile,writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
import {loadArtifact} from '../public/runtime.mjs';
const [artifact,fixture,out]=process.argv.slice(2),release=JSON.parse(await readFile(new URL('../public/release.json',import.meta.url),'utf8')),ref=JSON.parse(await readFile(fixture,'utf8'));
const b=await readFile(artifact),raw=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),loadStart=performance.now(),m=await loadArtifact(raw,release),loadMs=performance.now()-loadStart;
const cases=ref.tokenizer_cases.map(x=>{assert.deepEqual(m.t.encode(x.text),x.ids);assert.equal(m.t.decode(x.ids),x.text);return {text:x.text,parity:true}});
const probes=[];
for(const p of ref.prompts){
 const ids=m.prompt(p.question);assert.deepEqual(ids,p.ids);
 const c=m.cache();let y;for(const i of ids)y=m.step(i,c);
 let delta=0;for(let i=0;i<y.length;i++)delta=Math.max(delta,Math.abs(y[i]-p.logits[i]));
 const result=await m.generate(ids,8);const exact=JSON.stringify(result.token_ids)===JSON.stringify(p.generated);
 probes.push({question:p.question,full_vocab_max_abs_delta:delta,greedy_tokens_exact:exact,reference_tokens:p.generated,actual_tokens:result.token_ids,ttft_ms:result.ttft_ms,decode_tps:result.decode_tps,answer:result.answer});console.log(probes.at(-1));
}
let integrityRejected=false;new Uint8Array(raw)[raw.byteLength-1]^=1;try{await loadArtifact(raw,release)}catch(e){integrityRejected=e.message.includes('SHA-256 mismatch')}
assert.ok(integrityRejected);
const passed=probes.every(x=>x.greedy_tokens_exact&&x.full_vocab_max_abs_delta<.001);
await writeFile(out,JSON.stringify({schema:'auro.browser-parity.v1',checkpoint_sha256:release.checkpoint_sha256,artifact_sha256:release.artifact_sha256,kernel:m.kernel,execution:'Node.js, same portable CPU engine used by browser worker',node:process.version,load_ms:loadMs,tokenizer_cases:cases,probes,integrity_rejected:integrityRejected,passed,limits:'Three short greedy probes; no general quality or cross-device speed claim.'},null,2));assert.ok(passed)
