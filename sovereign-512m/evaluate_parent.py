"""Fixed-sample independent evaluation. No benchmark rows enter the training dataset."""
from pathlib import Path
import argparse, json, hashlib, sys, math
import numpy as np, torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent/"work"
from auro_foundry.generation import load_model
from auro_foundry.dataset import _sha256_file
torch.set_num_threads(2)
@torch.no_grad()
def nll(model,ids):
    length=128; max_blocks=min(128,(len(ids)-1)//length)
    # equally spaced blocks spanning each held-out language stream, not just beginning.
    starts=np.linspace(0,len(ids)-length-1,max_blocks,dtype=np.int64)
    loss=0.; count=0
    for i in range(0,len(starts),4):
        arr=torch.tensor(np.stack([ids[int(j):int(j)+length+1] for j in starts[i:i+4]]),dtype=torch.long)
        out=model(arr[:,:-1],arr[:,1:])
        loss+=float(out.loss)*arr[:,:-1].numel();count+=arr[:,:-1].numel()
    return {"nll":loss/count,"token_positions":count,"perplexity":math.exp(loss/count)}
@torch.no_grad()
def option_score(model,ids,answer):
    x=torch.tensor([ids+answer],dtype=torch.long)
    logits=model(x).logits[0,len(ids)-1:len(ids)+len(answer)-1]
    probs=F.log_softmax(logits,dim=-1)
    return float(probs.gather(1,torch.tensor(answer).view(-1,1)).mean())
def boolq(model,tok,rows):
    out=[]; choices=[tok.encode(" no"),tok.encode(" yes")]
    for row in rows:
        r=row["row"];question=r["question"];passage=r["passage"]
        before=[tok.bos_id,*tok.encode("Passage: ")];after=tok.encode("\nQuestion: "+question.rstrip("?")+"?\nAnswer:")
        allowed=min(256,model.config.max_seq_len)-len(before)-len(after)-max(map(len,choices))
        ids=tok.encode(passage)
        prompt=before+ids[:max(0,allowed)]+after
        scores=[option_score(model,prompt,c) for c in choices]
        ans=bool(r["answer"]);pred=scores[1]>scores[0]
        out.append({"row_idx":row["row_idx"],"answer":ans,"prediction":pred,"no_score":scores[0],"yes_score":scores[1],"passage_truncated":len(ids)>allowed})
    return {"n":len(out),"accuracy":sum(r["answer"]==r["prediction"] for r in out)/len(out),"majority_baseline":max(sum(r["answer"] for r in out),sum(not r["answer"] for r in out))/len(out),"passages_truncated":sum(r["passage_truncated"] for r in out),"rows":out}
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoints",nargs="+",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--data-dir",type=Path,required=True);p.add_argument("--boolq-source",type=Path,required=True);args=p.parse_args()
    source=args.boolq_source; page=json.loads(source.read_text()); rows=page["rows"]
    assert len(rows)==100 and all(r["row_idx"]==i for i,r in enumerate(rows))
    corpus="\n".join(json.loads(l)["text"] for l in (args.data_dir/"corpus.jsonl").read_text().splitlines() if json.loads(l)["split"]=="train").casefold()
    overlaps=[]
    for r in rows:
        q=r["row"]["question"].casefold();passage=r["row"]["passage"].casefold()
        if q in corpus or passage[:120] in corpus:overlaps.append(r["row_idx"])
    del corpus
    report={"schema":"auro.experimental.fixed_eval.v1","protocol":{"language_nll":"same equally spaced 128 blocks x 128 tokens per whole-title held-out language stream","boolq":"google/boolq validation first 100 rows, choice mean log probability, zero-shot, head-truncated passage to 256 context; not an official leaderboard score","source":"https://huggingface.co/datasets/google/boolq","source_sha256":_sha256_file(source),"substring_overlap_indices":overlaps,"limitations":"Only exact case-folded substring scan, not exhaustive semantic decontamination. This small truncated sample cannot certify ability."},"models":[]}
    for ck in args.checkpoints:
        model,tok,meta,dev=load_model(ck,"cpu")
        ls={}
        for f in sorted((args.data_dir/"dataset").glob("eval-language-*.bin")):
            ls[f.stem.replace("eval-language-","")]=nll(model,np.memmap(f,dtype="<u4",mode="r"))
        b=boolq(model,tok,rows)
        report["models"].append({"run":ck.parent.name,"checkpoint_sha256":_sha256_file(ck),"nll_by_language":ls,"boolq_subset":b})
        print(ck.parent.name, {k:round(v["nll"],4) for k,v in ls.items()},b["accuracy"],flush=True)
    args.output.write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
