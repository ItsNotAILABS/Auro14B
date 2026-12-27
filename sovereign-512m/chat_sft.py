"""Train trusted role-token dialogue with assistant-only next-token loss."""
from pathlib import Path
import argparse, hashlib, json, math, random, time
import torch
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
ROOT=Path(__file__).resolve().parent
SYSTEM="You are AURO for SENDA. Answer clearly in English or Spanish. Explain, verify, and never claim a transaction or live data without evidence."

def prefix(tok, question):
    return [tok.bos_id,tok.control_id("<system>"),*tok.encode(SYSTEM),tok.control_id("<user>"),*tok.encode(question),tok.control_id("<assistant>")]

def example(tok, row, length):
    p=prefix(tok,row["user"]); answer=[*tok.encode(row["assistant"]),tok.eos_id]
    if len(p)+len(answer)>length+1:
        raise ValueError(f"dialogue exceeds context: {row['id']} ({len(p)+len(answer)})")
    tokens=p+answer
    x=tokens[:-1]; y=[-100]*(len(p)-1)+answer
    pad=length-len(x)
    return x+[tok.pad_id]*pad,y+[-100]*pad

def batches(examples,indices,device):
    xs,ys=zip(*(examples[i] for i in indices))
    return torch.tensor(xs,device=device),torch.tensor(ys,device=device)

@torch.no_grad()
def loss_eval(model,examples,device):
    model.eval();total=count=0
    for start in range(0,len(examples),8):
        x,y=batches(examples,list(range(start,min(start+8,len(examples)))),device)
        loss=model(x,y).loss
        n=int(y.ne(-100).sum())
        total+=float(loss)*n;count+=n
    return total/count

@torch.no_grad()
def sample(model,tok,question,device):
    model.eval();ids=prefix(tok,question)
    x=torch.tensor([ids],device=device)
    out=model.generate(x,max_new_tokens=100,temperature=0,top_k=None,top_p=None,repetition_penalty=1.0,eos_token_id=tok.eos_id)
    return tok.decode(out[0,len(ids):].tolist())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--run-name",default="senda-dialogue")
    p.add_argument("--dialogue-data",type=Path,default=ROOT/"data/dialogues.jsonl")
    p.add_argument("--checkpoint",type=Path,default=ROOT/"runs/language-pretrain/final.pt")
    args=p.parse_args()
    model,tok,meta,device=load_model(args.checkpoint,"cpu")
    rows=[json.loads(line) for line in args.dialogue_data.read_text().splitlines()]
    training=[r for r in rows if r["split"]=="train"]; validation=[r for r in rows if r["split"]=="validation"]
    max_len=model.config.max_seq_len
    training_ex=[example(tok,r,max_len) for r in training]; val_ex=[example(tok,r,max_len) for r in validation]
    before=loss_eval(model,val_ex,device)
    inspect=[validation[i] for i in (4,5,20,40)]
    before_samples=[{"id":r["id"],"prompt":r["user"],"generated":sample(model,tok,r["user"],device)} for r in inspect]
    print("SFT initial heldout assistant loss",before,flush=True)
    torch.manual_seed(20261221);rng=random.Random(42)
    groups=[{"params":[p for p in model.parameters() if p.ndim>=2],"weight_decay":.02},
            {"params":[p for p in model.parameters() if p.ndim<2],"weight_decay":0}]
    optimizer=torch.optim.AdamW(groups,lr=.0008,betas=(.9,.95))
    history=[];processed=0;start=time.monotonic()
    out=ROOT/"runs"/args.run_name;out.mkdir(parents=True,exist_ok=True)
    for step in range(args.steps):
        model.train();optimizer.zero_grad(set_to_none=True)
        idx=rng.sample(range(len(training_ex)),8)
        x,y=batches(training_ex,idx,device)
        # trim all-padding suffix dynamically while preserving assistant mask
        end=int(y.ne(-100).nonzero()[:,1].max())+1
        x,y=x[:,:end],y[:,:end]
        loss=model(x,y).loss
        if not torch.isfinite(loss):raise FloatingPointError("non-finite SFT loss")
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):raise FloatingPointError("non-finite SFT grad")
        lr=.00008+(.0008-.00008)*.5*(1+math.cos(math.pi*step/max(args.steps-1,1)))
        for g in optimizer.param_groups:g["lr"]=lr
        optimizer.step();processed+=int(y.ne(-100).sum())
        if step==0 or (step+1)%25==0 or step+1==args.steps:
            result={"step":step+1,"train_loss":float(loss),"heldout_assistant_loss":loss_eval(model,val_ex,device),"supervised_tokens":processed,"lr":lr}
            history.append(result);print(json.dumps(result),flush=True)
    ck=out/"final.pt"
    # portable model and optimizer state; SFT is a new stage, not a continuation of exact pretraining resume.
    torch.save({"schema":"auro.senda.sft.v1","model":model.state_dict(),"optimizer":optimizer.state_dict(),"model_config":model.config.to_dict(),"tokenizer_path":"tokenizer.json","step":args.steps,"tokens_seen":processed,
                "evidence":{"tokenizer_sha256":tok.digest(),"parent_checkpoint_sha256":_sha256_file(args.checkpoint),"dialogues_sha256":_sha256_file(args.dialogue_data),"step_unit":"sft_optimizer_update","train_dialogues":len(training),"validation_dialogues":len(validation)}},ck)
    ck.with_suffix(".pt.sha256").write_text(_sha256_file(ck)+"\n")
    tok.save(out/"tokenizer.json")
    after_samples=[{"id":r["id"],"prompt":r["user"],"generated":sample(model,tok,r["user"],device),"reference":r["assistant"]} for r in inspect]
    receipt={"schema":"auro.senda.sft.receipt.v1","parameters":meta["parameters"],"train_dialogues":len(training),"validation_dialogues":len(validation),"optimizer_updates":args.steps,"supervised_tokens":processed,
             "initial_heldout_assistant_loss":before,"final_heldout_assistant_loss":history[-1]["heldout_assistant_loss"],"history":history,
             "duration_seconds":time.monotonic()-start,"checkpoint_sha256":_sha256_file(ck),"parent_checkpoint_sha256":_sha256_file(args.checkpoint),"before_samples":before_samples,"after_samples":after_samples,
             "limitations":"Some held-out prompts paraphrase seen intents and target answers; additional general held-out intents may differ. Loss measures next-token fit, not independent task accuracy. Raw generated outputs are ungraded and may be unsafe or wrong."}
    (out/"sft-receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k not in ("history","before_samples","after_samples")},ensure_ascii=False),flush=True)

if __name__=="__main__":main()
