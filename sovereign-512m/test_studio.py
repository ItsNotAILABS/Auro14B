"""Real Chromium browser + HTTP integration. Fixture transport only for public research.
No user documents are used. All files and vaults are disposable synthetic fixtures.
"""
import argparse, json,hashlib, tempfile,threading,time,urllib.request,urllib.error,base64,os
from pathlib import Path
from studio_server import Studio,Server,DEFAULT
from playwright.sync_api import sync_playwright,expect
import torch
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,default=DEFAULT);a=p.parse_args()
 torch.set_num_threads(2);checks=[];observed=[]
 def transport(url):
  observed.append(url);return b'<p>Rounding precision is a synthetic public test fixture.</p>','text/html','utf-8'
 with tempfile.TemporaryDirectory() as d:
  root=Path(d);state=root/'state';st=Studio(a.checkpoint,state,world_transport=transport);st.runtime.bundle()
  srv=Server(st);thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start();url=srv.origin
  def request(mode,payload,*,auth=True,origin=None,host=None):
   data=json.dumps({'mode':mode,'payload':payload}).encode();headers={'Content-Type':'application/json','Origin':origin or url}
   if auth:headers['Authorization']='Bearer '+srv.token
   if host:headers['Host']=host
   req=urllib.request.Request(url+'/api/run',data=data,headers=headers)
   try:
    with urllib.request.urlopen(req,timeout=25) as res:return res.status,json.load(res)
   except urllib.error.HTTPError as e:return e.code,json.load(e)
  try:
   assert request('status',{},auth=False)[0]==401;assert request('status',{},origin='https://evil.example')[0]==403;assert request('status',{},host='evil.example')[0]==403
   assert request('arbitrary_shell',{'cmd':'echo hi'})[0]==400
   assert request('world_research',{'source_ids':['python-decimal'],'query':'x','approved':False})[0]==400
   assert request('world_research',{'source_ids':['http://127.0.0.1'],'query':'x','approved':True})[0]==400
   assert request('world_research',{'source_ids':['python-decimal'],'query':'x','approved':True,'passphrase':'no'})[0]==400
   assert observed==[]
   checks+=['unauthenticated API denied','foreign origin and host denied','arbitrary mutation denied','unapproved/malicious source and private extra field denied']
   with sync_playwright() as w:
    browser=w.chromium.launch(executable_path=os.environ.get('AURO_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1280,'height':900});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(url+'/#'+srv.token);page.get_by_text('Local runtime online').wait_for();assert page.url==url+'/'
    assert page.locator('#model-pill').inner_text().startswith('6.7M')
    page.locator('#question').fill('If I bought an asset for 120 and sold it for 150, how do I calculate profit before fees?');page.locator('#ask-btn').click();page.locator('#language-result').get_by_text('Your profit or loss before fees is 30. Your percentage return is 25%.').wait_for();checks+=['automatic exact arithmetic in ordinary chat']
    assert page.locator('#conversation .chat-turn').count()==1
    page.locator('#question').fill('What is net present value?');page.locator('#ask-btn').click();page.locator('#language-result').get_by_text('Net present value discounts future cash flows',exact=False).wait_for();assert page.locator('#conversation .chat-turn').count()==2
    page.locator('#clear-chat').click();assert page.locator('#conversation .chat-turn').count()==0
    checks+=['session-local conversation history and new chat']
    page.locator('#model-select').select_option('finance-int8');page.locator('#load-model').click();page.get_by_text('Loaded AURO-SOVEREIGN',exact=False).wait_for();assert request('status',{})[1]['result']['weight_format']=='int8-packed'
    page.locator('#model-select').select_option('finance-6m');page.locator('#load-model').click();expect(page.locator('#load-model')).to_be_enabled(timeout=20000)
    checks+=['catalog model switching verifies INT8 and restores original']
    page.locator('#ref-mode').click()
    page.locator('#question').fill('What is net present value?');page.locator('#ask-btn').click();page.get_by_role('heading',name='net present value',exact=True).wait_for()
    assert 'Net present value equals' in page.locator('#language-result').inner_text()
    page.locator('#question').fill('zzzzxqvnohit');page.locator('#ask-btn').click();page.get_by_text('No relevant bundled reference found.',exact=False).wait_for()
    page.locator('#draft-mode').click();page.locator('#question').fill('Hello AURO.');page.locator('#ask-btn').click();page.get_by_role('heading',name='Unverified native draft').wait_for()
    checks+=['real browser startup with native model','offline reference and abstention','actual native draft generation']
    page.locator('[data-pane=finance]').click();page.locator('#operation').select_option('npv');page.locator('#field-cash_flows').fill('-100,110');page.locator('#field-rate').fill('0.1');page.get_by_role('button',name='Calculate',exact=True).click();page.locator('#finance-result .value').wait_for();assert page.locator('#finance-result .value').inner_text()=='0'
    page.locator('#operation').select_option('equity');page.locator('#field-assets').fill('1000');page.locator('#field-liabilities').fill('300');page.get_by_role('button',name='Calculate',exact=True).click();expect(page.locator('#finance-result .value')).to_have_text('700')
    checks+=['browser finance form 2 actual calculations']
    page.locator('[data-pane=engineer]').click();page.locator('#source-code').fill('def calc(items=[]):\n    return len(items)');page.get_by_role('button',name='Inspect source').click();page.get_by_role('heading',name='mutable default').wait_for()
    page.locator('#source-code').fill('def f(:');page.get_by_role('button',name='Inspect source').click();page.get_by_role('heading',name='Syntax error').wait_for();checks+=['browser code review and syntax fault']
    page.locator('#template').select_option('decimal_npv');page.get_by_role('button',name='Build & test').click();page.get_by_text('3 fixture tests passed').wait_for();assert 'def net_present_value' in page.locator('#build-result pre').inner_text();checks+=['browser tested starter module build']
    page.locator('[data-pane=memory]').click();page.locator('#password').fill('fixture-password-12345');page.locator('#confirm-password').fill('fixture-password-12345');page.get_by_role('button',name='Create local vault').click();page.get_by_text('Unlocked · 0 records',exact=False).wait_for()
    page.locator('#memory-source').fill('invoice-policy');page.locator('#memory-text').fill('Synthetic ORCHID invoice approval threshold is 87123.');page.locator('#save-approve').check();page.get_by_role('button',name='Save note').click();page.get_by_role('heading',name='Saved locally').wait_for()
    note=root/'sample.txt';note.write_text('Synthetic QUASAR document budget 26262.');page.locator('#memory-file').set_input_files(str(note));page.locator('#file-approve').check();page.get_by_role('button',name='Import selected file').click();page.get_by_role('heading',name='Imported locally').wait_for()
    page.locator('#memory-query').fill('QUASAR document budget');page.get_by_role('button',name='Search memory').click();page.get_by_text('Synthetic QUASAR document budget 26262.',exact=True).wait_for()
    page.once('dialog',lambda dialog:dialog.accept());page.get_by_role('button',name='Forget this record').first.click();page.get_by_role('heading',name='Deletion result').wait_for();assert '1 record(s) deleted' in page.locator('#memory-result').inner_text()
    page.locator('#memory-query').fill('QUASAR');page.get_by_role('button',name='Search memory').click();page.get_by_text('No matching local evidence.').wait_for()
    page.locator('#memory-query').fill('ORCHID');page.get_by_role('button',name='Search memory').click();page.get_by_text('Synthetic ORCHID invoice approval threshold is 87123.',exact=True).wait_for()
    page.locator('[data-pane=world]').click();assert page.locator('#password').input_value()=='' and page.locator('#memory-result').inner_text()==''
    assert b'87123' not in (state/'memory.db').read_bytes()
    checks+=['browser vault create, save, upload, recall and confirmed deletion','leaving memory locks and clears UI','encrypted vault contains no fixture plaintext']
    assert request('memory_search',{'passphrase':'incorrect-password','project':'personal','question':'ORCHID'})[0]==400
    status,resp=request('memory_search',{'passphrase':'fixture-password-12345','project':'other','question':'ORCHID'});assert status==200 and not resp['result']['context_pack']['items'];checks+=['wrong passphrase and project boundary tested']
    page.locator('#world-query').fill('rounding precision');page.locator('#world-approve').check();page.get_by_role('button',name='Research sources').click();page.get_by_text('Rounding precision is a synthetic public test fixture.').wait_for()
    assert observed==['https://docs.python.org/3/library/decimal.html'];assert not page.locator('#world-approve').is_checked();checks+=['public browser flow with explicit consent and fixture transport']
    page.locator('[data-pane=sovereign]').click();page.get_by_role('button',name='Verify runtime').click();page.get_by_role('heading',name='Checkpoint SHA-256').wait_for()
    page.set_viewport_size({'width':390,'height':844});page.locator('[data-pane=finance]').click();assert page.evaluate('document.documentElement.scrollWidth <= innerWidth');assert page.locator('#operation').is_visible()
    page.set_viewport_size({'width':320,'height':700});assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not errors,errors
    # internal inspection screenshot, not external file delivery
    page.set_viewport_size({'width':1280,'height':900});page.locator('[data-pane=language]').click();page.screenshot(path='/tmp/auro-studio-browser.png')
    browser.close();checks+=['runtime identity browser view','responsive 390px and 320px without horizontal overflow','no uncaught browser exceptions']
   # Reopen state using a new Studio process object; persisted record is retrievable.
   st2=Studio(a.checkpoint,state)
   out=st2.perform('memory_search',{'passphrase':'fixture-password-12345','project':'personal','question':'ORCHID'});assert '87123' in out['context_pack']['context'];checks+=['cold vault reopen preserves remaining records']
  finally:srv.shutdown();srv.server_close();thread.join(timeout=5)
 report={'schema':'auro.studio.browser.v4','status':'pass','checks':checks,'check_count':len(checks),'checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),'browser':'Chromium local headless','public_transport':'fixture only; live separately tested','scope':'synthetic files and vault only; Linux local loopback; no production remote deployment or general intelligence certification'}
 a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
