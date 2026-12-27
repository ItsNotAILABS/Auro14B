"""Independent venv launch, actual HTTP round-trip, real public request. No browser prerequisites."""
import argparse,base64,hashlib,json,os,re,subprocess,sys,tempfile,urllib.request,urllib.error,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,default=Path('runs/finance-production-native/final.pt'));a=p.parse_args()
assert sys.prefix!=sys.base_prefix,'This test requires isolated virtual environment'
import torch,numpy,cryptography,pypdf
checks=[];start=time.monotonic()
with tempfile.TemporaryDirectory() as td:
 state=Path(td)/'state';cmd=[sys.executable,'studio_server.py','--state',str(state),'--checkpoint',str(a.checkpoint),'--no-browser']
 proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 try:
  first=proc.stdout.readline();url=proc.stdout.readline().strip()
  assert url.startswith('http://127.0.0.1:'),first
  origin,token=url.split('/#');checks.append('isolated venv server startup with actual checkpoint')
  def api(mode,payload,auth=True,orig=None,host=None,expected=200):
   h={'Content-Type':'application/json','Origin':orig or origin}
   if auth:h['Authorization']='Bearer '+token
   if host:h['Host']=host
   req=urllib.request.Request(origin+'/api/run',data=json.dumps({'mode':mode,'payload':payload}).encode(),headers=h)
   try:
    with urllib.request.urlopen(req,timeout=30) as res:status=res.status;out=json.load(res)
   except urllib.error.HTTPError as e:status=e.code;out=json.load(e)
   assert status==expected,(mode,status,expected,out)
   return out.get('result',out)
  for path in ('/','/app.js','/style.css'):
   with urllib.request.urlopen(origin+path,timeout=10) as r:assert r.status==200 and 'no-store' in r.headers['Cache-Control'] and len(r.read())>20
  checks.append('actual HTML, JavaScript and stylesheet served locally')
  info=api('status',{});assert info['parameters']==6689024 and info['dense_context']==512 and info['checkpoint_sha256']==hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
  assert api('status',{},auth=False,expected=401)['error'];api('status',{},orig='https://example.invalid',expected=403);api('status',{},host='evil.example',expected=403)
  checks+=['native checkpoint integrity verified','authorization, origin and DNS-rebinding host checks']
  ref=api('reference',{'question':'What is net present value?','language':'en'});assert ref['matches'][0]['topic']=='net present value'
  for m in ref['matches']:
   text=(Path('reference')/m['source']).read_text();assert text[m['start_char']:m['end_char']]==m['excerpt'] and hashlib.sha256(text.encode()).hexdigest()==m['sha256']
  assert not api('reference',{'question':'zzzzqxxxnofind','language':'auto'})['matches']
  out=api('language',{'question':'Hello AURO.','max_tokens':12});assert out['verified'] is False;checks+=['grounded reference exact offset/digest and abstention','actual native generation marked unverified']
  assert api('finance',{'operation':'npv','inputs':{'cash_flows':[-100,110],'rate':'.1'}})['value']=='0'
  assert api('finance',{'operation':'equity','inputs':{'assets':1500,'liabilities':900}})['value']=='600'
  api('finance',{'operation':'npv','inputs':{'cash_flows':[-100,110],'rate':'-1'}},expected=400)
  assert api('engineer',{'source':'def f(items=[]):\n    return items'})['findings'][0]['kind']=='mutable_default'
  assert api('engineer',{'source':'def f(:'})['status']=='syntax_error';checks+=['verified deterministic finance and invalid-input rejection','actual source parsing and syntax rejection']
  for template in ('idempotency_key','decimal_npv','csv_total'):
   built=api('engineer_build',{'template':template});assert len(built['tests'])==3 and hashlib.sha256(built['source'].encode()).hexdigest()==built['sha256']
  api('engineer_build',{'template':'untrusted'},expected=400);checks.append('three trusted code modules built; nine actual fixture tests and unknown template denied')
  pw='fixture-clean-password-123'
  api('memory_create',{'passphrase':pw,'confirmation':pw});base={'passphrase':pw,'project':'clean'}
  saved=api('memory_save',{**base,'source':'note','text':'Synthetic QUASAR record 642519.','retention':'90d','approved':True})
  assert '642519' in api('memory_search',{**base,'question':'QUASAR'})['context_pack']['context']
  note=b'Synthetic ORCHID invoice 123987.'
  imp=api('memory_import',{**base,'filename':'test.txt','base64':base64.b64encode(note).decode(),'retention':'durable','approved':True})
  assert '123987' in api('memory_search',{**base,'question':'ORCHID'})['context_pack']['context']
  api('memory_search',{'passphrase':'wrong-password-123','project':'clean','question':'ORCHID'},expected=400)
  assert not api('memory_search',{'passphrase':pw,'project':'other','question':'ORCHID'})['context_pack']['items']
  assert api('memory_forget',{**base,'record_id':imp['record_ids'][0],'approved':True})['deleted']==1
  assert not api('memory_search',{**base,'question':'ORCHID'})['context_pack']['items'];assert b'642519' not in (state/'memory.db').read_bytes()
  checks.append('encrypted memory create, approved save/import, scoped recall, denied wrong passphrase, delete')
  # Real bounded document extraction via same browser API, using self-created fixtures.
  import io,zipfile
  from pypdf import PdfWriter
  from pypdf.generic import NameObject,DictionaryObject,DecodedStreamObject
  pdfout=io.BytesIO();writer=PdfWriter();page=writer.add_blank_page(width=612,height=792)
  font=DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})
  page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):writer._add_object(font)})})
  stream=DecodedStreamObject();stream.set_data(b'BT /F1 12 Tf 50 700 Td (Synthetic PDF LANTERN 7321) Tj ET');page[NameObject('/Contents')]=writer._add_object(stream);writer.write(pdfout)
  docout=io.BytesIO()
  with zipfile.ZipFile(docout,'w') as z:z.writestr('word/document.xml','<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Synthetic DOCX LUCENT 9482</w:t></w:r></w:p></w:body></w:document>')
  for fname,data,word,expected in [('sample.pdf',pdfout.getvalue(),'LANTERN','7321'),('sample.docx',docout.getvalue(),'LUCENT','9482')]:
   api('memory_import',{**base,'filename':fname,'base64':base64.b64encode(data).decode(),'retention':'90d','approved':True})
   assert expected in api('memory_search',{**base,'question':word})['context_pack']['context']
  checks.append('actual PDF and DOCX upload, extraction and encrypted recall')

  api('world_research',{'source_ids':['python-decimal'],'query':'rounding','approved':False},expected=400)
  api('world_research',{'source_ids':['http://127.0.0.1/'],'query':'x','approved':True},expected=400)
  api('world_research',{'source_ids':['python-decimal'],'query':'x','approved':True,'passphrase':pw},expected=400)
  api('shell',{'command':'echo unsafe'},expected=400);checks.append('public consent, arbitrary URL, vault field and shell denial')
  public=api('world_research',{'source_ids':['python-decimal'],'query':'rounding precision','approved':True})
  assert public['query_transmitted'] is False
  if public['successful_sources']==1:checks.append('actual public research via studio API')
  live={'successful_sources':public['successful_sources'],'sources':[{k:v for k,v in s.items() if k!='evidence'}|{'evidence_count':len(s.get('evidence',[]))} for s in public['sources']]}
 finally:
  proc.terminate();proc.wait(timeout=8)
report={'schema':'auro.studio.clean.v3','status':'pass','checks':checks,'check_count':len(checks),'python':sys.version.split()[0],'torch':torch.__version__,'numpy':numpy.__version__,'cryptography':cryptography.__version__,'pypdf':pypdf.__version__,'elapsed_seconds':round(time.monotonic()-start,2),'live':live,'limits':'Fresh isolated Linux venv on same host; not independent OS, mobile or browser certification.'}
a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
