from pathlib import Path
import json
def metrics(path):
 d=json.loads(Path(path+'.eval.json').read_text())
 tasks=d.pop('probes')
 n=sum(r['targets'] for r in d.values())
 result={'targets':n,'nll':sum(r['nll']*r['targets'] for r in d.values())/n,'token_hits':sum(r['correct'] for r in d.values())}
 for k,rows in [('python',tasks[:4]),('finance',tasks[4:])]:
  result[k]={'unconstrained':sum(r['top_token']==64+r['expected'] for r in rows),'forced_digit':sum(r['digit_choice']==r['expected'] for r in rows),'n':len(rows)}
 return result
scores={name:metrics(name) for name in ['AURO-512M-SFT-v7.pt','bank-0.pt']}
print(json.dumps(scores,indent=2))
