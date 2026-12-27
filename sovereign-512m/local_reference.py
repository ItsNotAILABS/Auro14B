"""Offline reference lookup, exact excerpts, no generated factual claims."""
from pathlib import Path
import math,re,unicodedata,hashlib
from collections import Counter
ROOT=Path(__file__).resolve().parent/'reference'
STOP=set('a an the and of to for is in on how what do does can you me about explain tell with my el la los las de del un una en para que qué cómo como se es y por favor explica dime'.split())
def words(s):
 return [w for w in re.findall(r'[^\W_]{2,}',unicodedata.normalize('NFKC',s).casefold()) if w not in STOP]
class ReferenceIndex:
 def __init__(self):
  self.entries=[]
  files=[ROOT/'finance-production-english.md',ROOT/'finance-production-spanish.md',ROOT/'memory-architecture.md',*sorted((ROOT/'senda').glob('*.md'))]
  for p in files:
   txt=p.read_text(encoding='utf8');sha=hashlib.sha256(txt.encode()).hexdigest()
   heads=list(re.finditer(r'^#{1,4}\s+(.+)$',txt,re.M))
   for i,h in enumerate(heads):
    end=heads[i+1].start() if i+1<len(heads) else len(txt);body=txt[h.end():end];start=h.end()+len(body)-len(body.lstrip());body=body.strip()
    if not body:continue
    # bounded paragraph excerpts; retain exact character indices
    for m in re.finditer(r'\S[\s\S]{0,799}(?=\n\n|$)|\S[\s\S]{0,799}',body):
     quote=m.group().strip()
     if not quote:continue
     self.entries.append({'topic':h.group(1),'source':p.relative_to(ROOT).as_posix(),'sha256':sha,'start_char':start+m.start(),'end_char':start+m.start()+len(quote),'excerpt':quote,'lang':'es' if 'spanish' in p.name else 'en','terms':Counter(words(quote)),'head':Counter(words(h.group(1)))})
  self.df=Counter()
  for e in self.entries:self.df.update(set(e['terms'])|set(e['head']))
 def search(self,query,language='auto'):
  if not isinstance(query,str) or not 1<=len(query.encode())<=1024 or language not in ('auto','en','es'):raise ValueError('bounded reference question and language required')
  terms=set(words(query));rank=[]
  for e in self.entries:
   if language!='auto' and e['lang']!=language:continue
   found=terms&(set(e['terms'])|set(e['head']))
   if not found:continue
   # prefer exact topic phrase, independent of body verbosity
   score=sum(math.log1p(len(self.entries)/(1+self.df[w]))*(3 if w in e['head'] else 1) for w in found)
   if ' '.join(words(e['topic'])) and ' '.join(words(e['topic'])) in ' '.join(words(query)):score+=8
   if len(found)==1 and next(iter(found)) not in e['head'] and self.df[next(iter(found))]>len(self.entries)*.1:continue
   rank.append((score,e))
  rank.sort(key=lambda x:-x[0]);out=[];seen=set()
  for score,e in rank:
   key=(e['source'],e['topic'])
   if key in seen:continue
   seen.add(key);out.append({k:v for k,v in e.items() if k not in ('terms','head','lang')}|{'relevance':round(score,3)})
   if len(out)==4:break
  return {'status':'reference_matches' if out else 'no_matching_reference','matches':out,'network_used':False,'warning':'Exact local excerpts; relevance scoring is not proof of correctness or currentness.'}
