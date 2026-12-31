import pyarrow.parquet as pq
import json,hashlib,os,time
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
seen=set();report={}
for lang in ['en','es','pt','fr']:
 src=lang+'.parquet';count=0;dupes=0
 with open(lang+'.bank.tmp','w') as out:
  for batch in pq.ParquetFile(src).iter_batches(batch_size=512,columns=['id','text']):
   for row in batch.to_pylist():
    for line in row['text'].splitlines():
     if not 128<=len(line)<=1200 or 'http' in line or '@' in line:continue
     line=' '.join(line.split())
     if len(line)<128:continue
     h=hashlib.sha256(line.lower().encode()).digest()[:16]
     if h in seen:dupes+=1;continue
     seen.add(h)
     out.write(row['id']+'\t'+line+'\n')
     count+=1
     if count==550000:break
    if count==550000:break
   if count==550000:break
 os.replace(lang+'.bank.tmp',lang+'.bank')
 report[lang]=dict(passages=count,duplicates=dupes,source=digest(src),bank=digest(lang+'.bank'))
 print(lang,report[lang],flush=True)
 open('bank.json','w').write(json.dumps(report,indent=2))
