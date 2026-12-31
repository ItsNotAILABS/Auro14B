from full import *
import subprocess,gc
t.set_num_threads(4)
def prompt(q):return json.loads(subprocess.check_output(['node','prompt.mjs'],input=q.encode()))
@t.no_grad()
def evaluate(path):
 src=load(path);w=weights(src);del src
 rows=[];seen=set()
 for line in open('tokens.jsonl'):
  r=json.loads(line)
  if r['s']=='dev' and r['d'] not in seen:
   seen.add(r['d']);rows.append(r)
 inputs=t.nn.utils.rnn.pad_sequence([t.tensor(r['ids'][:-1]) for r in rows],batch_first=True)
 z=forward(w,inputs)
 result={}
 for j,r in enumerate(rows):
  y=t.tensor(r['ids'][1+r['mask']:]);out=z[j,r['mask']:r['mask']+len(y)]
  result[r['d']]=dict(nll=float(F.cross_entropy(out,y)),correct=int((out.argmax(1)==y).sum()),targets=len(y))
 print(path,result,flush=True)
 # Expected results are computed by running only these fixed, authored Python expressions.
 tasks=[('Python: len(set([3,3,7])) =',len(set([3,3,7]))),('Python: sum([2,3,4]) =',sum([2,3,4])),('Python: 19 // 4 =',19//4),('Python: max([1,7,3]) =',max([1,7,3])),('Sales 9 minus cost 4. Gross profit?',9-4),('Assets 8 and liabilities 6. Equity?',8-6),('Price 3, quantity 2. Revenue?',3*2),('Cash of 5 plus 3. Total?',5+3)]
 queries=[prompt(q+' One digit only.') for q,y in tasks]
 pred=forward(w,t.nn.utils.rnn.pad_sequence([t.tensor(p) for p in queries],batch_first=True))
 scores=[]
 for i,(q,y) in enumerate(tasks):
  a=pred[i,len(queries[i])-1];scores.append(dict(question=q,expected=y,top_token=int(a.argmax()),digit_choice=int(a[64:74].argmax())))
 result['probes']=scores
 Path(path+'.eval.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
 for p in sys.argv[1:]:evaluate(p);gc.collect()
