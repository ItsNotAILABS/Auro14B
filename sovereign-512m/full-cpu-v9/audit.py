import json,sys,hashlib
from pathlib import Path
from full import load,sha,base,t
from backup import fingerprint
t.set_num_threads(1)
def main(path):
 src=load(path)
 w=src['model'];old=load(base)['model']
 assert sha(base)==src['parent']
 assert src['tokenizer']==sha('tokenizer.json')
 assert src['bank_hash']==sha('bank.json')
 assert src['data']==sha('tokens.jsonl')
 values={};total=0
 for k,v in w.items():
  if k=='lm_head.weight':continue
  assert t.isfinite(v).all()
  values[k]=int((v!=old[k]).sum())
  total+=v.numel()
 assert total==512024064 and len(values)==164
 steps={int(s['step'].item()) for s in src['optimizer']['state'].values()}
 assert steps=={len(src['log'])+src['bank_cursor']}
 report=dict(parameters=total,changed=sum(values.values()),tensors_changed=sum(x>0 for x in values.values()),parent=src['parent'],weights=fingerprint(w),sha256=sha(path),optimizer_steps=steps.pop(),bank_cursor=src['bank_cursor'],targets=src['bank_targets']+sum(r['targets'] for r in src['log']),domain_updates=src['log'],bank_hash=src['bank_hash'])
 print({k:v for k,v in report.items() if k!='domain_updates'})
 Path('audit.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main(sys.argv[1])
