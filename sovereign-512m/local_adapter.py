"""Optional per-user low-rank personalization. Shared base is never overwritten.
Operator explicitly approves training pairs. Adapter exists only in encrypted vault.
"""
from __future__ import annotations
import io,hashlib,random,json
from pathlib import Path
import torch
from torch import nn
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from chat_sft import prefix
from private_memory import _secret
class LowRank(nn.Module):
    def __init__(self,base,rank=4):
        super().__init__();self.base=base;self.rank=rank;self.scale=2.
        self.A=nn.Parameter(torch.empty(rank,base.in_features));self.B=nn.Parameter(torch.zeros(base.out_features,rank));nn.init.normal_(self.A,std=.02)
        for p in base.parameters():p.requires_grad_(False)
    def forward(self,x):return self.base(x)+(x@self.A.T)@self.B.T*self.scale
def attach(model,rank=4):
    if type(rank) is not int or not 1<=rank<=16:raise ValueError("rank limit")
    for p in model.parameters():p.requires_grad_(False)
    modules={}
    for i,b in enumerate(model.layers):
        for group,name in ((b.attention,"query"),(b.attention,"value"),(b.mlp,"down")):
            old=getattr(group,name);w=LowRank(old,rank);setattr(group,name,w)
            modules[f"{i}/{type(group).__name__}/{name}"]=w
    return modules
def base_fingerprint(modules,model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:continue
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def pairs_for(tok,rows,maxlen):
    out=[]
    for r in rows:
        if not isinstance(r,dict) or set(r)!={"user","assistant"} or not all(isinstance(v,str) and 0<len(v.encode())<=2048 for v in r.values()):raise ValueError("invalid approved training pair")
        _secret(r["user"]);_secret(r["assistant"]);p=prefix(tok,r["user"]);a=[*tok.encode(r["assistant"]),tok.eos_id]
        if len(p)+len(a)>maxlen:raise ValueError("pair exceeds dense context")
        out.append((p+a[:-1],[-100]*(len(p)-1)+a))
    return out
def batch(rows,pad):
    n=max(len(x) for x,y in rows)
    return torch.tensor([x+[pad]*(n-len(x)) for x,y in rows]),torch.tensor([y+[-100]*(n-len(y)) for x,y in rows])
@torch.no_grad()
def loss(m,t,rows):
    m.eval();x,y=batch(rows,t.pad_id);return float(m(x,y,loss_only=True).loss)
def train(vault,checkpoint,rows,*,project,approved=False,steps=40,rank=4,resume=False):
    if approved is not True:raise ValueError("separate local-training consent required")
    if not isinstance(rows,list) or not 2<=len(rows)<=64 or type(steps) is not int or not 1<=steps<=160:raise ValueError("bounded local personalization")
    torch.manual_seed(201);m,t,meta,_=load_model(checkpoint,"cpu");hash_before=_sha256_file(checkpoint)
    examples=pairs_for(t,rows,m.config.max_seq_len);mods=attach(m,rank)
    resumed=False
    if resume:
        blob=vault.load_adapter(project=project,checkpoint_hash=hash_before)
        if blob is None:raise ValueError("no prior adapter for this exact project and checkpoint")
        state=torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
        if state.get("rank")!=rank:raise ValueError("rank mismatch")
        restore(mods,state,hash_before);resumed=True
    original=base_fingerprint(mods,m);initial=loss(m,t,examples);params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.004,weight_decay=.01);rng=random.Random(201)
    for i in range(steps):
        m.train();opt.zero_grad(set_to_none=True);x,y=batch(rng.sample(examples,min(4,len(examples))),t.pad_id)
        error=m(x,y,loss_only=True).loss
        if not torch.isfinite(error):raise FloatingPointError("nonfinite private adapter loss")
        error.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm):raise FloatingPointError("nonfinite private adapter gradient")
        opt.step()
    final=loss(m,t,examples)
    if base_fingerprint(mods,m)!=original or _sha256_file(checkpoint)!=hash_before:raise AssertionError("base mutated")
    state={"schema":"auro.private.adapter.v1","checkpoint_sha256":hash_before,"rank":rank,"state":{k:{"A":w.A.detach().cpu(),"B":w.B.detach().cpu()} for k,w in mods.items()}}
    f=io.BytesIO();torch.save(state,f);receipt=vault.store_adapter(f.getvalue(),project=project,checkpoint_hash=hash_before,approved=True)
    return {"initial_training_nll":initial,"final_training_nll":final,"updates":steps,"resumed_existing_adapter":resumed,"trainable_params":sum(p.numel() for p in params),"base_parameter_fingerprint_unchanged":True,"base_file_unchanged":True,"adapter_encrypted_bytes":receipt["encrypted_bytes"],"checkpoint_sha256":hash_before,"receipt":receipt["receipt"],"limits":"Training-pair fit only, no generalization or privacy against an unlocked process; synthetic test not real user data."}
def restore(mods,state,digest):
    if state.get("schema")!="auro.private.adapter.v1" or state.get("checkpoint_sha256")!=digest:raise ValueError("adapter base identity mismatch")
    if set(mods)!=set(state["state"]):raise ValueError("adapter layout mismatch")
    for k,w in mods.items():
        for name in ("A","B"):
            v=state["state"][k][name];p=getattr(w,name)
            if v.shape!=p.shape or not torch.isfinite(v).all():raise ValueError("invalid adapter tensor")
            with torch.no_grad():p.copy_(v)

def load_personalized(vault,checkpoint,*,project):
    m,t,meta,device=load_model(checkpoint,"cpu");digest=_sha256_file(checkpoint)
    blob=vault.load_adapter(project=project,checkpoint_hash=digest)
    if blob is None:return m,t,False
    state=torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
    mods=attach(m,state["rank"]);restore(mods,state,digest)
    return m.eval(),t,True
