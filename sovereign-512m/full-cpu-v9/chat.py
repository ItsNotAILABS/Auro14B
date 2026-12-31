from full import *
import subprocess
@t.inference_mode()
def sample(path,questions,limit=28):
 w=weights(load(path));E=w['token_embedding.weight']
 token=json.load(open('tokenizer.json'))['token_bytes_hex']
 results=[]
 for q in questions:
  ids=json.loads(subprocess.check_output(['node','prompt.mjs'],input=q.encode()))
  if len(ids)+limit>512:raise ValueError('Input too long')
  x=E[t.tensor([ids])]
  past={}
  output=[]
  for i in range(limit):
   pos=0 if not i else len(ids)+i-1
   for l in range(18):
    def get(k):return w[f'layers.{l}.{k}.weight']
    z=F.rms_norm(x,(1536,),get('attention_norm'),1e-5)
    n=x.size(1)
    angle=t.arange(pos,pos+n)[:,None]*(10000**(-t.arange(0,32,2)/32))
    def proj(k):
     a=F.linear(z,get('attention.'+k)).view(1,n,-1,32).transpose(1,2)
     if k!='value':
      u,v=a[...,::2],a[...,1::2]
      a=t.stack([u*angle.cos()-v*angle.sin(),u*angle.sin()+v*angle.cos()],-1).flatten(-2)
     return a if k=='query' else a.repeat_interleave(2,1)
    Q,K,V=map(proj,['query','key','value'])
    if i:K,V=t.cat([past[l][0],K],2),t.cat([past[l][1],V],2)
    past[l]=K,V
    z=F.scaled_dot_product_attention(Q,K,V,is_causal=not i)
    x=x+F.linear(z.transpose(1,2).reshape(1,n,-1),get('attention.output'))
    h=F.rms_norm(x,(1536,),get('mlp_norm'),1e-5)
    x=x+F.linear(F.silu(F.linear(h,get('mlp.gate')))*F.linear(h,get('mlp.up')),get('mlp.down'))
   next_id=F.linear(F.rms_norm(x[:,-1],(1536,),w['final_norm.weight'],1e-5),E).argmax().item()
   if next_id==2:break
   output.append(next_id);x=E[t.tensor([[next_id]])]
  answer=b''.join(bytes.fromhex(token.get(str(j),'')) for j in output).decode(errors='replace')
  results.append(dict(question=q,answer=answer,tokens=len(output),ended=next_id==2))
  print(results[-1],flush=True)
 return results
if __name__=='__main__':
 result=sample(sys.argv[1],sys.argv[2:] or ['Hello! What can you do?','Hola, ¿cómo estás?','Bonjour, comment ça va ?'])
 Path(sys.argv[1]+'.chat.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
