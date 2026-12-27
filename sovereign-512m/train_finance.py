"""Continue actual AURO weights on finance, production, privacy and routing."""
from pathlib import Path
import argparse,collections,random,json,time,math
import numpy as np,torch
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from chat_sft import example,prefix,batches
ROOT=Path(__file__).resolve().parent
def tokens(tok,r,max_len):
    if r.get("system"):
        p=[tok.bos_id,tok.control_id("<system>"),*tok.encode(r["system"]),tok.control_id("<user>"),*tok.encode(r["user"]),tok.control_id("<assistant>")]
    else:p=prefix(tok,r["user"])
    a=[*tok.encode(r["assistant"]),tok.eos_id];x=p+a
    if len(x)>max_len:raise ValueError(r["id"])
    return x[:-1],[-100]*(len(p)-1)+a
def pad(rows,pad):
    n=max(len(x) for x,y in rows)
    return torch.tensor([x+[pad]*(n-len(x)) for x,y in rows]),torch.tensor([y+[-100]*(n-len(y)) for x,y in rows])
@torch.inference_mode()
def evaluate(m,t,vs):
    m.eval(); report={}
    for kind,rows in vs.items():
        count=total=0;right=cn=0
        for i in range(0,len(rows),8):
            chunk=rows[i:i+8];x,y=pad(chunk,t.pad_id)
            out=m(x,y);n=int(y.ne(-100).sum());count+=n;total+=float(out.loss)*n
            if kind=="route":
                loc=y.ne(-100).int().argmax(1);valid=[t.encode(str(k))[0] for k in range(1,6)];z=out.logits[torch.arange(len(chunk)),loc][:,valid];pred=torch.tensor(valid)[z.argmax(-1)];right+=int((pred==y[torch.arange(len(chunk)),loc]).sum());cn+=len(chunk)
        report[kind]={"assistant_nll":total/count,"target_positions":count,"rows":len(rows),**({"constrained_route_accuracy":right/cn} if cn else {})}
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument("--parent",type=Path,required=True);p.add_argument("--base-data",type=Path,required=True);p.add_argument("--steps",type=int,default=220);p.add_argument("--threads",type=int,default=3);p.add_argument("--run-name",default="finance-production-native");a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(982);rng=random.Random(982)
    m,t,meta,_=load_model(a.parent,"cpu");fp=ROOT/"data/curriculum.jsonl"
    data=[json.loads(l) for l in fp.read_text().splitlines()];g={k:[tokens(t,r,m.config.max_seq_len) for r in data if r["task"]==k and r["split"]=="train"] for k in ("concept","numeric","route")};v={k:[tokens(t,r,m.config.max_seq_len) for r in data if r["task"]==k and r["split"]=="validation"] for k in g}
    old=[json.loads(l) for l in (a.base_data/"mixed-dialogues.jsonl").read_text().splitlines()];old=[example(t,r,m.config.max_seq_len) for r in old if r["split"]=="train"]
    replay=np.memmap(a.base_data/"dataset/train.bin",dtype="<u4",mode="r")
    out=ROOT/"runs"/a.run_name;out.mkdir(parents=True,exist_ok=True);start=time.monotonic();before=evaluate(m,t,v);print("BASE",json.dumps(before),flush=True)
    groups=[{"params":[p for p in m.parameters() if p.ndim>=2],"weight_decay":.02},{"params":[p for p in m.parameters() if p.ndim<2],"weight_decay":0.}]
    opt=torch.optim.AdamW(groups,lr=.0003,betas=(.9,.95));hist=[];positions=collections.Counter()
    for i in range(a.steps):
        m.train();opt.zero_grad(set_to_none=True);losses={}
        # Separate task buckets; short routing inputs do not pay for long padding.
        for kind,n,w in (("concept",4,.32),("numeric",3,.20),("route",4,.23)):
            x,y=pad(rng.sample(g[kind],n),t.pad_id);loss=m(x,y,loss_only=True).loss;(w*loss).backward();positions[kind]+=int(y.ne(-100).sum());losses[kind]=float(loss.detach())
        x,y=batches(old,rng.sample(range(len(old)),2),"cpu");end=int(y.ne(-100).nonzero()[:,1].max())+1
        loss=m(x[:,:end],y[:,:end],loss_only=True).loss;(.15*loss).backward();positions["chat_replay"]+=int(y.ne(-100).sum())
        off=rng.randrange(len(replay)-129);z=torch.tensor(np.asarray(replay[off:off+129]).astype(np.int64))[None,:]
        loss=m(z[:,:-1],z[:,1:]).loss;(.10*loss).backward();positions["language_replay"]+=128
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm)
        lr=.00003+.00027*.5*(1+math.cos(math.pi*i/max(1,a.steps-1)))
        for group in opt.param_groups:group["lr"]=lr
        opt.step()
        if i==0 or (i+1)%25==0 or i+1==a.steps:
            rec={"step":i+1,"losses":losses,"target_positions":dict(positions),"lr":lr};hist.append(rec);print(json.dumps(rec),flush=True)
    ck=out/"final.pt";tmp=out/"final.pt.tmp";evidence={"tokenizer_sha256":t.digest(),"parent_checkpoint_sha256":_sha256_file(a.parent),"curriculum_sha256":_sha256_file(fp),"language_replay_sha256":_sha256_file(a.base_data/"dataset/train.bin"),"dialogue_replay_sha256":_sha256_file(a.base_data/"mixed-dialogues.jsonl"),"step_unit":"specialist_sft_optimizer_update"}
    cfg=m.config.to_dict();cfg["model_id"]="AURO-SOVEREIGN-6.7M-Finance-Production-v1"
    torch.save({"schema":"auro.sovereign.finance-sft.v1","model":m.state_dict(),"optimizer":opt.state_dict(),"model_config":cfg,"tokenizer_path":"tokenizer.json","step":a.steps,"tokens_seen":sum(positions.values()),"evidence":evidence},tmp);tmp.replace(ck);ck.with_suffix(".pt.sha256").write_text(_sha256_file(ck)+"\n");t.save(out/"tokenizer.json")
    after=evaluate(m,t,v);receipt={"schema":"auro.finance-training-receipt.v1",**evidence,"checkpoint_sha256":_sha256_file(ck),"parameters":meta["parameters"],"optimizer_updates":a.steps,"target_positions":dict(positions),"training_pool":{x:len(y) for x,y in g.items()},"before":before,"after":after,"history":hist,"duration_seconds":time.monotonic()-start,"limits":"Small CPU research model. Teacher-forced concept/numeric loss is not reasoning accuracy. Synthetic routing; no customer data or live finance."}
    (out/"training-receipt.json").write_text(json.dumps(receipt,indent=2));print("FINAL",json.dumps(after),flush=True)
if __name__=="__main__":main()
