// End-to-end release gate: real browser, real public weights, no injected responses.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {setTimeout as delay} from 'node:timers/promises';
import puppeteer from 'puppeteer-core';
import chromium from '@sparticuz/chromium';
import {SAFE_MODEL} from '../src/runtime-policy.js';
import {writeFile} from 'node:fs/promises';
const url='http://127.0.0.1:4173';
const server=spawn(process.execPath,['node_modules/vite/bin/vite.js','preview','--host','127.0.0.1','--port','4173','--strictPort'],{stdio:'inherit'});
let browser,page;
const receipt={schema:'auro.browser-inference.v1',model:SAFE_MODEL,dtype:'q8',device:'wasm',browser:'Chromium mobile viewport (not iOS WebKit)',trials:[]};
try{
 for(let i=0;i<60;i++){try{if((await fetch(url)).ok)break}catch{}if(i===59)throw Error('Preview server unavailable');await delay(250)}
 browser=await puppeteer.launch({args:[...chromium.args.filter(a=>a!=='--single-process'),'--disable-dev-shm-usage'],executablePath:process.env.CHROME_BIN||await chromium.executablePath(),headless:true});
 page=await browser.newPage();
 await page.setViewport({width:390,height:844,isMobile:true,hasTouch:true,deviceScaleFactor:1});
 page.on('pageerror',e=>console.error('PAGE ERROR',e.message));
 page.on('console',m=>{if(m.type()==='error'||m.type()==='warn')console.log('BROWSER',m.text().slice(0,600))});
 page.on('response',r=>{if(r.status()>=400)console.log('HTTP',r.status(),r.url().split('?')[0])});
 page.on('requestfailed',r=>console.log('REQUEST FAILED',r.url().split('?')[0],r.failure()?.errorText));
 await page.goto(url,{waitUntil:'networkidle2',timeout:60000});
 await page.waitForFunction(()=>document.body.dataset.screen==='chat',{timeout:30000});
 await page.evaluate(()=>navigator.serviceWorker.ready);
 await page.waitForFunction(()=>!!navigator.serviceWorker.controller,{timeout:60000});
 await page.click('#openModels');
 await page.select('#chatModelSelect',SAFE_MODEL);await page.select('#chatPrecision','q8');await page.select('#chatBackend','wasm');
 const wait=async phase=>{await page.waitForFunction(p=>{const x=document.querySelector('#runtimePhase')?.textContent;return x===p||x==='failed'}, {timeout:240000},phase);const status=await page.$eval('#runtimePhase',e=>e.textContent);assert.equal(status,phase,await page.$eval('#chatLoadStatus',e=>e.textContent));};
 console.log('CERTIFY: install real weights');
 await page.click('#chatLoad');await wait('installed');
 await page.waitForFunction(()=>!document.querySelector('#chatCached').disabled,{timeout:15000});
 console.log('CERTIFY: initialize from persistent cache');
 await page.click('#chatCached');await wait('ready');
 await page.waitForFunction(()=>!document.querySelector('#send').disabled,{timeout:15000});
 async function generate(prompt){const count=await page.$eval('#messages .assistant',els=>els.length);await page.type('#prompt',prompt);await page.click('#send');await page.waitForFunction(count=>!document.querySelector('#send').disabled&&document.querySelectorAll('#messages .assistant').length>count,{timeout:180000},count);
 const output=await page.$eval('#messages .assistant:last-child div',e=>e.textContent);assert.ok(output.trim().length>0,'No generated text');
 const evidence=await page.evaluate(()=>JSON.parse(localStorage.getItem('auro-studio-v1')).receipts.filter(x=>x.schema==='auro.generation.v1').at(-1));
 assert.ok(evidence?.generatedTokens>0,'No actual generated tokens');receipt.trials.push({prompt,output:output.slice(0,500),tokens:evidence.generatedTokens,elapsedMs:evidence.elapsedMs});console.log('CERTIFY: generation',JSON.stringify(receipt.trials.at(-1)))}
 await generate('What is 2 plus 2? Answer briefly.');
 console.log('CERTIFY: offline reload');
 await page.setOfflineMode(true);await page.reload({waitUntil:'domcontentloaded',timeout:60000});
 await page.waitForFunction(()=>document.body.dataset.screen==='chat',{timeout:30000});
 await page.click('#openModels');await page.select('#chatModelSelect',SAFE_MODEL);await page.select('#chatPrecision','q8');await page.select('#chatBackend','wasm');await page.click('#chatCached');await wait('ready');await page.waitForFunction(()=>!document.querySelector('#send').disabled,{timeout:15000});await generate('Name a color.');
 receipt.offlineReload=true;receipt.browserVersion=await browser.version();receipt.status='PASS';await writeFile('dist/runtime-certification.json',JSON.stringify(receipt,null,2));console.log('AURO_REAL_BROWSER_PASS',JSON.stringify(receipt));
}catch(e){if(page){try{console.error('LAST UI',await page.evaluate(()=>({phase:document.querySelector('#runtimePhase')?.textContent,notice:document.querySelector('#chatNotice')?.textContent,status:document.querySelector('#chatLoadStatus')?.textContent}))) }catch{}}throw e}
finally{await browser?.close();server.kill()}
