import {readFile,writeFile} from 'node:fs/promises';import assert from 'node:assert/strict';import {loadArtifact} from '../public/runtime.mjs';
const [file,out]=process.argv.slice(2),release=JSON.parse(await readFile(new URL('../public/release.json',import.meta.url),'utf8')),b=await readFile(file),raw=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),records=[];
const questions=['What is profit?','¿Qué es una auditoría?','Comment vérifier une source?'];
for(const kernel of ['reference','simd']){
 const m=await loadArtifact(raw,release,{kernel});await m.generate(m.prompt('Warm up.'),4);
 for(const question of questions){const x=await m.generate(m.prompt(question),8);records.push({question,kernel:m.kernel,token_ids:x.token_ids,ttft_ms:x.ttft_ms,decode_tps:x.decode_tps})}
}
const a=records.slice(0,3),c=records.slice(3);assert.ok(a.every((x,i)=>JSON.stringify(x.token_ids)===JSON.stringify(c[i].token_ids)));const avg=x=>x.reduce((s,j)=>s+j.decode_tps,0)/x.length,meanTtft=x=>x.reduce((s,j)=>s+j.ttft_ms,0)/x.length;
const summary={schema:'auro.browser-kernel-comparison.v1',checkpoint_sha256:release.checkpoint_sha256,artifact_sha256:release.artifact_sha256,records,reference_tps:avg(a),simd_tps:avg(c),decode_speed_ratio:avg(c)/avg(a),prefill_speed_ratio:meanTtft(a)/meanTtft(c),all_greedy_sequences_exact:true,limits:'Same Node host; sequential warm runs, three prompts; no browser device performance promise.'};await writeFile(out,JSON.stringify(summary,null,2));console.log(summary.decode_speed_ratio,summary.prefill_speed_ratio)
