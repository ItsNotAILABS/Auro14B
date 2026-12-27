import os,sys,threading,functools,http.server,json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
root=Path(__file__).resolve().parents[1]/'public'
class Handler(http.server.SimpleHTTPRequestHandler):
 def end_headers(self):
  for item in json.loads((root.parent/'vercel.json').read_text())['headers'][0]['headers']:self.send_header(item['key'],item['value'])
  super().end_headers()
s=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(root)))
threading.Thread(target=s.serve_forever,daemon=True).start()
origin=f'http://127.0.0.1:{s.server_port}'
base=Path(sys.argv[1])
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/usr/bin/chromium'),args=['--no-sandbox'])
 p=b.new_page(viewport={'width':390,'height':844})
 errors=[]; external=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.on('request',lambda r:external.append(r.url) if not r.url.startswith(origin) else None)
 p.goto(origin+'/desk.html')
 for label,answer in zip(['Margin','Equity','Profit','Spread','LTV','Arithmetic','Español'],['36%','475','45','200 bps','60%','1481.4','36%']):
  p.get_by_text(label,exact=True).click();p.click('#run');expect(p.locator('#results strong')).to_have_text(answer)
 assert p.evaluate('document.documentElement.scrollWidth<=window.innerWidth+1')
 p.fill('#task','1 / 0');p.click('#run');expect(p.locator('#results strong')).to_have_count(0)
 p.set_input_files('#mini',next(base.glob('NOVA*.zip')))
 expect(p.locator('#miniState')).to_contain_text('Verified',timeout=90000)
 p.set_input_files('#auro',list(base.glob('AURO-512M-Continual-v6-FP16.zip.part*')))
 expect(p.locator('#auroState')).to_contain_text('Verified',timeout=180000)
 expect(p.locator('#target')).to_have_value('both')
 p.get_by_text('Margin',exact=True).click();p.click('#run')
 expect(p.locator('#review')).to_be_visible(timeout=240000)
 results=p.locator('#results').inner_text()
 assert results.count('unverified draft')==2 and p.input_value('#final')=='gross margin: 36%' and not errors and not external,results
 p.click('#reject');expect(p.locator('#results strong')).to_have_count(0)
 p.click('#unload');expect(p.locator('#target')).to_have_value('math')
 print(json.dumps(dict(chromium=b.version,source='loopback with deployment CSP',examples_passed=7,zero_division_blocked=True,results=results,external_requests=external,rejected_and_unloaded=True),indent=2))
 b.close()
s.shutdown()
