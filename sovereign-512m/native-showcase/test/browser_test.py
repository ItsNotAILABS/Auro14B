"""Real Chromium integration: upload exact user artifact, worker decode, encrypted memory."""
import argparse,json,threading,functools,http.server,time,os
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
p=argparse.ArgumentParser();p.add_argument('--artifact',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1]/'public'
class Handler(http.server.SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
 def end_headers(self):
  for item in json.loads((root.parent/'vercel.json').read_text())['headers'][0]['headers']:self.send_header(item['key'],item['value'])
  super().end_headers()
s=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(root)));threading.Thread(target=s.serve_forever,daemon=True).start()
origin=f'http://127.0.0.1:{s.server_port}'
try:
 with sync_playwright() as pw:
  browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH','/usr/bin/chromium'),args=['--no-sandbox']);page=browser.new_page(viewport={'width':1280,'height':900});errors=[];external=[]
  page.on('pageerror',lambda e:errors.append(str(e)));page.on('request',lambda r:external.append(r.url) if not r.url.startswith(origin) else None)
  page.goto(origin);page.locator('#eval .metric').last.wait_for();page.locator('#artifact').set_input_files(a.artifact);expect(page.locator("#state")).to_have_text("VERIFIED",timeout=60000)
  note='Northwind revenue was 125 and expenses were 80.';password='test-only passphrase 42'
  page.locator('#note').fill(note);page.locator('#pass').fill(password);page.locator('#saveNote').click();expect(page.locator("#memoryState")).to_contain_text("Encrypted note saved",timeout=10000)
  ciphertext=page.evaluate("localStorage.getItem('auro-native-evidence-v1')");assert note not in ciphertext and password not in ciphertext
  page.locator('#note').fill('');page.locator('#pass').fill(password);page.locator('#unlockNote').click();expect(page.locator("#note")).to_have_value(note,timeout=10000)
  page.locator('#include').check();page.locator('#question').fill('What is profit?');page.locator('#max').select_option('12');page.locator('#send').click();expect(page.locator("#receipt")).to_contain_text("SHA-256",timeout=90000)
  result=page.locator('#receipt').inner_text();native=page.locator('.message.assistant > div').last.inner_text();assert native.strip() and not errors and not external
  with page.expect_download() as download:page.locator('#export').click()
  receipt=json.loads(Path(download.value.path()).read_text());assert receipt['generated_tokens']>0 and receipt['local_evidence_sha256'] and not receipt['network_used'] and 'answer' not in receipt
  page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth+1')
  path=a.output;path.write_text(json.dumps({'schema':'auro.browser-e2e.v1','status':'PASS','chromium':browser.version,'receipt':receipt,'rendered_receipt':result,'raw_answer':native,'external_requests':external,'errors':errors,'encrypted_note_roundtrip':True,'mobile_layout_no_horizontal_overflow':True,'limits':'Local Chromium browser, imported user-held artifact; not live public weights, semantic quality or device-specific performance certification.'},indent=2))
  page.screenshot(path='/tmp/auro-native-showcase-mobile.png',full_page=True);browser.close()
finally:s.shutdown()
