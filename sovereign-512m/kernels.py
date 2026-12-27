"""High/mid-level native training operations; strict causal padding trim."""
import torch
from chat_sft import batches
@torch.no_grad()
def loss_eval_trimmed(model,examples,device):
    model.eval();total=count=0
    for start in range(0,len(examples),8):
        x,y=batches(examples,list(range(start,min(start+8,len(examples)))),device)
        # Causal model: tokens after the last supervised target cannot
        # influence any scored position. Preserve interior masked prompt tokens.
        active=y.ne(-100)
        n=int(active.sum())
        if n==0:continue
        end=int(active.nonzero()[:,1].max())+1
        loss=model(x[:,:end],y[:,:end]).loss
        total+=float(loss)*n;count+=n
    if count==0:raise ValueError("evaluation has no supervised targets")
    return total/count
