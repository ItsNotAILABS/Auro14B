"""Train an independent FinQA first-operation classifier. No formula execution from data."""
import torch as t, re, hashlib, json,collections
t.set_num_threads(2);t.manual_seed(911)
rows=json.load(open('finqa.json'))
ops=['add','subtract','multiply','divide','table_sum','table_average','table_max','table_min','greater','exp']
splits=collections.defaultdict(list)
def features(q):
 words=re.findall('[a-z]+|[0-9]+',q.lower())
 return [int(hashlib.sha256(w.encode()).hexdigest()[:8],16)%8192 for w in words+[a+' '+b for a,b in zip(words,words[1:])]]
seen=set()
for r in rows:
 q=r['qa']['question'];op=r['qa']['program'].split('(')[0]
 if op not in ops or q in seen or not features(q):continue
 seen.add(q)
 company=r['id'].split('/')[0]
 k=int(hashlib.sha256(company.encode()).hexdigest(),16)%10
 splits['test' if k==0 else 'dev' if k==1 else 'train'].append((features(q),ops.index(op)))
net=t.nn.Sequential(t.nn.EmbeddingBag(8192,32,mode='sum'),t.nn.Linear(32,64),t.nn.ReLU(),t.nn.Linear(64,len(ops)))
opt=t.optim.AdamW(net.parameters(),lr=.006)
def batch(x):
 items,labels=zip(*x)
 lengths=t.tensor([len(a) for a in items])
 h=net[0](t.tensor([v for a in items for v in a]),lengths.cumsum(0)-lengths)
 return net[1:](h),t.tensor(labels)
@t.no_grad()
def evaluate(split):
 z,y=batch(splits[split]);return dict(total=len(y),correct=int((z.argmax(1)==y).sum()),baseline=int((y==majority).sum()),loss=float(t.nn.functional.cross_entropy(z,y)))
majority=collections.Counter(y for a,y in splits['train']).most_common(1)[0][0]
best=1e9
for epoch in range(14):
 for idx in t.randperm(len(splits['train'])).split(96):
  z,y=batch([splits['train'][i] for i in idx]);opt.zero_grad()
  loss=t.nn.functional.cross_entropy(z,y);loss.backward();opt.step()
 dev=evaluate('dev')
 if dev['loss']<best:
  best=dev['loss'];selected=epoch+1;t.save(dict(state=net.state_dict(),ops=ops),'reason.pt')
net.load_state_dict(t.load('reason.pt',weights_only=True)['state'])
report=dict(parameters=sum(x.numel() for x in net.parameters()),selected_epoch=selected,majority=ops[majority],scores={s:evaluate(s) for s in splits})
print(report);open('reason.json','w').write(json.dumps(report,indent=2))
