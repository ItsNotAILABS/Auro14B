"""Independent-ish generated diagnostics, not financial competence certification."""
import argparse,json,re,math
from pathlib import Path
import torch
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from chat_sft import prefix
def generate(m,t,q,max_tokens=60):
    p=prefix(t,q);x=torch.tensor([p]);o=m.generate(x,max_new_tokens=max_tokens,temperature=0,top_k=None,top_p=None,repetition_penalty=1.,eos_token_id=t.eos_id)
    return t.decode(o[0,len(p):].tolist())
def first_number(s):
    values=re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?",s.replace(",",""))
    return float(values[-1]) if values else None
PROBES=[("Explain why final settlement is different from a quote.",[["settle","final","confirm","chain"],["quote","price"]]),("How do I protect another person's private documents when using a model?",[["private","local","scope","encrypt"],["permission","authoriz","approv","consent"]]),("How would you handle a repeated payment request?",[["idempot","duplicate","request"],["verify","receipt","reconcile","prior"]]),("What makes a database migration safe for production?",[["compatib","test","verify"],["backfill","rollback","additive","migration"]]),("¿Qué es la diferencia entre utilidad y efectivo?",[["utilidad","contable","devengo"],["efectivo","flujo","caja"]]),("Explain how bond prices react to a yield increase.",[["price","precio"],["yield","rate","rendimiento"],["negative","fall","down","minus","reduce"]]),("How does leverage affect risk?",[["leverage","exposure","margin"],["loss","risk","liquid"]]),("How do user-specific adapters differ from shared weights?",[["adapter","local","personal"],["base","shared","freeze","frozen"]])]
def main():
 p=argparse.ArgumentParser();p.add_argument("--checkpoints",nargs="+",type=Path,required=True);p.add_argument("--curriculum",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
 rows=[json.loads(l) for l in a.curriculum.read_text().splitlines()];nums=[r for r in rows if r["split"]=="validation" and r["task"]=="numeric"]
 # Frozen evenly spaced selection, separate heldout number ranges.
 ids=[round(i*(len(nums)-1)/19) for i in range(20)];nums=[nums[i] for i in ids]
 report={"schema":"auro.specialist.generated.v1","limits":"20 fictional numeric prompts; exact last numeric answer match is a weak diagnostic, not official task. 8 handcrafted keyword checks are not semantic correctness. No real financial recommendations, coding or live execution.","runs":[]}
 for ck in a.checkpoints:
  m,t,_,_=load_model(ck,"cpu");nr=[];cr=[]
  for r in nums:
   pred=generate(m,t,r["user"],48);exp=first_number(r["assistant"]);got=first_number(pred);nr.append({"question":r["user"],"reference":r["assistant"],"generated":pred,"expected":exp,"predicted_last_number":got,"pass":got is not None and got==exp})
  for q,groups in PROBES:
   pred=generate(m,t,q,64);low=pred.casefold();cr.append({"question":q,"generated":pred,"pass":all(any(w.casefold() in low for w in g) for g in groups)})
  run={"checkpoint_sha256":_sha256_file(ck),"run":ck.parent.name,"numeric_passes":sum(x["pass"] for x in nr),"numeric_n":len(nr),"lexical_passes":sum(x["pass"] for x in cr),"lexical_n":len(cr),"numeric_examples":nr,"lexical_examples":cr};report["runs"].append(run);print(run["run"],run["numeric_passes"],run["lexical_passes"],flush=True)
 a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
