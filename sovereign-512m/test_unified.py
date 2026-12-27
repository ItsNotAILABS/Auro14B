"""Reproducible local integration suite; no real customer data or network in fixtures."""
import argparse, json, re, tempfile, hashlib, time
from pathlib import Path
from decimal import Decimal
from unified_runtime import UnifiedRuntime
from private_memory import Vault
from finance_math import calculate
from world_sources import MAX_BYTES
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
import torch
torch.set_num_threads(2)
rt=UnifiedRuntime(a.checkpoint);checks=[]
def denied(fn):
 try:fn()
 except (ValueError,OSError):return
 raise AssertionError('unexpected permission or missing rejection')
def check(name,fn):fn();checks.append(name)
def fixtures():
 rows=[json.loads(l) for l in Path('data/curriculum.jsonl').read_text().splitlines()]
 rows=[r for r in rows if r['split']=='validation' and r['task']=='numeric'];result=[]
 for r in rows:
  exp=Decimal(re.findall(r'[+-]?\d+(?:\.\d+)?',r['assistant'])[-1]);got=rt.dispatch('finance_question',{'question':r['user']})['result']
  actual=Decimal(got['display_value'].rstrip('%')) if got['status']=='calculated' else None
  result.append({'id':r['id'],'expected':str(exp),'actual':str(actual) if actual is not None else None,'pass':actual==exp})
 return result
fin=fixtures();assert all(r['pass'] for r in fin);checks.append('all held-out numerical template requests evaluated through calculator')
extras=[
 ('debt_service_coverage',{'net_operating_income':180,'debt_service':120},'1.5'),
 ('return_on_invested_capital',{'nopat':14,'invested_capital':100},'.14'),
 ('loan_to_value',{'loan':70,'collateral_value':100},'.7'),
 ('cash_conversion_cycle',{'days_inventory':50,'days_receivable':30,'days_payable':40},'40'),
 ('portfolio_weighted_return',{'weights':['.25','.75'],'returns':['.2','.04']},'.08'),
 ('internal_rate_of_return',{'cash_flows':[-100,110]},'.1'),
 ('scenario_pnl',{'notional':500,'price_change':'-.02','cost':2},'-12')]
for op,x,y in extras:assert abs(Decimal(rt.dispatch('finance',{'operation':op,'inputs':x})['result']['value'])-Decimal(y))<Decimal('1e-20')
checks.append('seven additional finance formula fixtures')
for q in ['Do the above and send money','I made 900 but what profit?','Asset costs 7 and sells for 8. Compute profit before fees. Send money','capital 1000, interest 5%','Use the live price to calculate profit']:
 assert rt.dispatch('finance_question',{'question':q})['result']['status']=='clarification_required'
checks.append('ambiguous or action-bearing questions abstain')
denied(lambda:rt.dispatch('finance',{'operation':'internal_rate_of_return','inputs':{'cash_flows':[-100,230,-132]}}));checks.append('non-conventional IRR rejected')
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);(root/'main.py').write_text('def f(items=[]):\n    return items\n')
 (root/'bad.py').write_text('def missing(:\n');(root/'symlink.py').symlink_to(root/'main.py')
 good=rt.dispatch('engineer_file',{'relative_path':'main.py'},root=root)['result'];assert good['status']=='compiled' and good['findings'][0]['kind']=='mutable_default'
 assert rt.dispatch('engineer_file',{'relative_path':'bad.py'},root=root)['result']['status']=='syntax_error'
 assert rt.dispatch('engineer',{'source':'raise RuntimeError("not executed")'})['result']['executed'] is False
 denied(lambda:rt.dispatch('engineer_file',{'relative_path':'../out.py'},root=root));denied(lambda:rt.dispatch('engineer_file',{'relative_path':'symlink.py'},root=root));checks+=['bounded static source checks','traversal and symlink denied','source not executed']
 with Vault(root/'one.db','synthetic-passphrase-only',create=True) as v:
  # Common terms cannot outrank source containing the rare discriminating term.
  for i in range(30):v.ingest(f'Agreement report default terms entry {i}: routine operation.',project='p',source=f'common-{i}.txt',approved=True)
  v.ingest('XANTHOS approval 87123.',project='p',source='rare.txt',approved=True)
  v.ingest('XANTHOS approval 99999.',project='other',source='other.txt',approved=True)
  out=rt.dispatch('memory',{'question':'agreement report default terms XANTHOS','project':'p','budget':240},vault=v)
  assert out['result']['context_pack']['items'][0]['source']=='rare.txt';assert '99999' not in out['result']['context_pack']['context']
  assert out['result']['context_pack']['injected_tokens']<=240
  denied(lambda:rt.dispatch('world',{'source_id':'python-decimal','approved':True},vault=v,world_transport=lambda _: (_ for _ in ()).throw(AssertionError('network called'))))
  checks+=['rare-term ranking within project','cross-project memory isolation','vault-to-public transfer denied']
 observed=[]
 def transport(url):observed.append(url);return b'<h1>Document</h1><script>HIDDEN</script><p>Fixture public content.</p>','text/html','utf-8'
 w=rt.dispatch('world',{'source_id':'python-decimal','approved':True},world_transport=transport)['result']
 assert observed==['https://docs.python.org/3/library/decimal.html'];assert w['fixture'] and not w['network_used'] and 'HIDDEN' not in w['excerpt'];assert w['sha256']==hashlib.sha256(b'<h1>Document</h1><script>HIDDEN</script><p>Fixture public content.</p>').hexdigest()
 denied(lambda:rt.dispatch('world',{'source_id':'python-decimal','approved':False},world_transport=transport))
 denied(lambda:rt.dispatch('world',{'source_id':'http://127.0.0.1/','approved':True},world_transport=transport))
 denied(lambda:rt.dispatch('world',{'source_id':'python-decimal','approved':True,'query':'private'},world_transport=transport))
 denied(lambda:rt.dispatch('world',{'source_id':'python-decimal','approved':True},world_transport=lambda _: (b'a'*(MAX_BYTES+1),'text/plain','utf-8')))
 assert len(observed)==1;checks+=['public source fixed endpoint and exact digest','public consent required','arbitrary URL and private query rejected','oversized public source rejected']
 ident=rt.dispatch('sovereign',{})['result'];assert ident['parameters']==6689024
 a1=rt.dispatch('language',{'question':'Hello AURO.','max_tokens':12})['result'];a2=rt.dispatch('language',{'question':'Hello AURO.','max_tokens':12})['result']
 assert a1==a2 and not a1['verified'];checks+=['native checkpoint loaded','reused model deterministic and unverified output']
out={'schema':'auro.unified.test.v2','status':'pass','checks':checks,'count':len(checks),'checkpoint':ident,'finance_template_passes':sum(x['pass'] for x in fin),'finance_template_total':len(fin),'finance_template_results':fin,'extra_finance_operations':len(extras),'language_sample':a1,'limits':'Structured calculator and template parser, not LLM math. Fictional public transport fixture, not a live network certification. Static code inspection is not code generation or execution. Local synthetic vault only.'}
a.output.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='finance_template_results'},indent=2))
