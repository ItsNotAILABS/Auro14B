"""Public-only retrieval: fixed HTTPS endpoints, explicit consent, no redirects or private query."""
import hashlib, urllib.request, urllib.error, ssl, datetime, re, socket
from html.parser import HTMLParser
from urllib.parse import urlsplit
SOURCES={
 'sec-bonds':'https://www.investor.gov/introduction-investing/investing-basics/investment-products/bonds-or-fixed-income-products/bonds',
 'python-decimal':'https://docs.python.org/3/library/decimal.html',
 'python-sqlite':'https://docs.python.org/3/library/sqlite3.html',
 'fed-about':'https://www.federalreserve.gov/aboutthefed.htm',
}
MAX_BYTES=2*1024*1024
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):raise ValueError("redirect rejected")
class Text(HTMLParser):
 def __init__(self):super().__init__(convert_charrefs=True);self.hidden=0;self.parts=[]
 def handle_starttag(self,tag,attrs):
  if tag in ('script','style','noscript','template'):self.hidden+=1
  elif tag in ('p','h1','h2','h3','li','pre','br','tr'):self.parts.append('\n')
 def handle_endtag(self,tag):
  if tag in ('script','style','noscript','template'):self.hidden=max(0,self.hidden-1)
  elif tag in ('p','li','h1','h2','h3','pre','tr'):self.parts.append('\n')
 def handle_data(self,data):
  if not self.hidden:self.parts.append(data)
def _https(url):
 req=urllib.request.Request(url,headers={'User-Agent':'AURO-Sovereign-Research/2.0 (public read-only client)','Accept':'text/html,text/plain','Accept-Encoding':'identity'},method='GET')
 opener=urllib.request.build_opener(NoRedirect(),urllib.request.HTTPSHandler(context=ssl.create_default_context()))
 with opener.open(req,timeout=12) as r:
  if r.geturl()!=url or r.status!=200:raise ValueError("unexpected endpoint/status")
  typ=r.headers.get_content_type()
  if typ not in ('text/plain','text/html'):raise ValueError("unsupported content type")
  if r.headers.get('Content-Encoding','identity').lower()!='identity':raise ValueError("encoded response rejected")
  size=r.headers.get('Content-Length')
  if size and int(size)>MAX_BYTES:raise ValueError("source too large")
  data=r.read(MAX_BYTES+1)
  return data,typ,r.headers.get_content_charset() or 'utf-8'
def _extract(data,typ,encoding):
 if not isinstance(data,bytes) or not 0<len(data)<=MAX_BYTES:raise ValueError("source size")
 if typ not in ('text/plain','text/html'):raise ValueError("source type")
 text=data.decode(encoding,errors='strict')
 if typ=='text/html':
  h=Text();h.feed(text);h.close();text=''.join(h.parts)
 return '\n'.join(' '.join(x.split()) for x in text.splitlines() if x.strip())
def fetch(source_id,*,approved=False,transport=None):
 if approved is not True:raise ValueError("explicit approval required for public network")
 if not isinstance(source_id,str) or source_id not in SOURCES:raise ValueError("source ID not registered; no arbitrary URLs or private queries")
 url=SOURCES[source_id]
 data,typ,enc=(transport or _https)(url);text=_extract(data,typ,enc)
 return {'schema':'auro.world.source.v1','source_id':source_id,'url':url,'retrieved_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sha256':hashlib.sha256(data).hexdigest(),'extracted_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'bytes':len(data),'excerpt':text[:12000],'excerpt_truncated':len(text)>12000,'network_used':transport is None,'fixture':transport is not None,'external_mutation':False,'warning':'Untrusted source content; digest proves retrieved bytes, not factual correctness. No private data transmitted.'}

def research(source_ids,query,*,approved=False,transport=None):
 """Search the retrieved full public text locally. Query is never part of URL or headers."""
 if approved is not True:raise ValueError("explicit approval required")
 if not isinstance(source_ids,list) or not 1<=len(source_ids)<=4 or any(not isinstance(x,str) or x not in SOURCES for x in source_ids) or len(set(source_ids))!=len(source_ids):raise ValueError("choose one to four distinct registered sources")
 if not isinstance(query,str) or not 1<=len(query.encode())<=512 or not query.strip():raise ValueError("bounded local search text required")
 terms=set(re.findall(r'[^\W_]{2,}',query.casefold()))
 if not terms:raise ValueError("search terms required")
 reports=[]
 for sid in source_ids:
  url=SOURCES[sid]
  try:
   data,typ,enc=(transport or _https)(url);text=_extract(data,typ,enc)
  except (ValueError,OSError,UnicodeError,LookupError) as exc:
   reports.append({'source_id':sid,'url':url,'status':'fetch_failed','error_type':type(exc).__name__});continue
  digest=hashlib.sha256(data).hexdigest();text_hash=hashlib.sha256(text.encode()).hexdigest()
  matches=[]
  for m in re.finditer(r'[^\n]+',text):
   overlap=terms.intersection(re.findall(r'[^\W_]{2,}',m.group().casefold()))
   if overlap:
    start=m.start();end=min(m.end(),start+650)
    # Center long line excerpt on first matched term.
    if m.end()-start>650:
     local=next((z.start() for z in re.finditer(r'[^\W_]{2,}',m.group()) if z.group().casefold() in terms),0);start=max(m.start(),m.start()+local-150);end=min(m.end(),start+650)
    matches.append((len(overlap),start,end))
  picks=sorted(matches,key=lambda x:(-x[0],x[1]))[:4]
  reports.append({'source_id':sid,'url':url,'status':'retrieved','sha256':digest,'extracted_text_sha256':text_hash,'bytes':len(data),'retrieved_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'evidence':[{'text':text[start:end],'start_char':start,'end_char':end,'matched_terms':count,'offset_basis':'normalized_extracted_text'} for count,start,end in picks]})
 return {'schema':'auro.world.research.v1','sources':reports,'successful_sources':sum(x['status']=='retrieved' for x in reports),'network_used':transport is None,'fixture':transport is not None,'query_transmitted':False,'external_mutation':False,'warning':'Matches are exact excerpts, not a verified synthesis or guarantee of factual truth.'}
