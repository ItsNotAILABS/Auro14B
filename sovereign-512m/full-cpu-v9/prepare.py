import gzip,json,re,hashlib,random
from pathlib import Path
from collections import defaultdict
rng=random.Random(912)
groups=defaultdict(list);seen=set()
def add(domain,key,p,q=''):
 p=p.strip()
 if len(p)<60 or re.search(r'https?://|[\w.]+@[\w.]+|\d{10}',p+q):return
 h=hashlib.sha256(' '.join(p.lower().split()).encode()).hexdigest()
 if h in seen:return
 seen.add(h)
 split='dev' if int(hashlib.sha256(key.encode()).hexdigest(),16)%10==0 else 'train'
 groups[domain,split].append([domain,key,p[:1200],q,h])
for r in json.load(open('finqa.json')):
 for s in r['pre_text']+r['post_text']:
  if re.search('revenue|income|debt|cash|assets|margin|expense|profit',s,re.I):add('finance',r['filename'],s)
for file in ['python.rst','python2.rst']:
 for i,p in enumerate(Path(file).read_text().split('\n\n')):
  if not p.startswith('..'):add('coding',file+str(i),p)
prompts={};answers=[]
for l in gzip.open('oasst.gz'):
 r=json.loads(l);labels=r.get('labels') or {}
 if r.get('deleted') or r.get('synthetic') or not r.get('review_result') or r['lang'] not in ['en','es','pt','fr','de','it']:continue
 if any(labels.get(k,{}).get('value',1)>.1 for k in ('pii','spam','not_appropriate','violence','sexual_content','toxicity')):continue
 if r['role']=='prompter' and 4<len(r['text'])<90:prompts[r['message_id']]=r['text']
 elif r.get('rank')==0 and 60<=len(r['text'])<320 and labels.get('quality',{}).get('value',0)>=.6:answers.append(r)
for r in answers:
 if r['parent_id'] in prompts:add(r['lang'],r['message_tree_id'],r['text'],prompts[r['parent_id']])
with open('source.jsonl','w') as f:
 for (domain,s),g in groups.items():
  rng.shuffle(g);print(domain,s,len(g))
  for row in g:print(json.dumps([s,*row],ensure_ascii=False),file=f)
