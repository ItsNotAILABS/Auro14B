"""Local command interface. No network, no shared user memory, no write/execution tools."""
import argparse,json,getpass,os,sys
from pathlib import Path
from private_memory import Vault,ingest_file
from finance_math import calculate
from auro_foundry.tokenizer import AuroBPETokenizer
def main():
    p=argparse.ArgumentParser();p.add_argument("--vault",type=Path);p.add_argument("--project",default="personal");p.add_argument("--checkpoint",type=Path);p.add_argument("--tokenizer",type=Path);p.add_argument("--threads",type=int,default=2)
    sub=p.add_subparsers(dest="cmd",required=True);sub.add_parser("init")
    a=sub.add_parser("remember");a.add_argument("--source",required=True);a.add_argument("--kind",default="knowledge");a.add_argument("--retention",default="90d");a.add_argument("--sensitivity",default="confidential");a.add_argument("--approve",action="store_true")
    a=sub.add_parser("import");a.add_argument("file",type=Path);a.add_argument("--approve",action="store_true");a.add_argument("--retention",default="90d");a.add_argument("--sensitivity",default="confidential")
    a=sub.add_parser("recall");a.add_argument("query");a.add_argument("--budget",type=int,default=240);a.add_argument("--allow-restricted",action="store_true")
    a=sub.add_parser("ask");a.add_argument("question");a.add_argument("--budget",type=int,default=240);a.add_argument("--draft",action="store_true");a.add_argument("--adapter",action="store_true")
    a=sub.add_parser("correct");a.add_argument("record");a.add_argument("--source",required=True);a.add_argument("--approve",action="store_true")
    a=sub.add_parser("forget");a.add_argument("record");a.add_argument("--approve",action="store_true")
    sub.add_parser("stats");sub.add_parser("purge-expired")
    a=sub.add_parser("calculate");a.add_argument("operation");a.add_argument("json_inputs")
    a=sub.add_parser("train-adapter");a.add_argument("approved_pairs",type=Path);a.add_argument("--approve",action="store_true");a.add_argument("--steps",type=int,default=40);a.add_argument("--continue-adapter",action="store_true")
    a=sub.add_parser("delete-adapter");a.add_argument("--approve",action="store_true")
    a=p.parse_args()
    if a.cmd=="calculate":print(json.dumps(calculate(a.operation,json.loads(a.json_inputs)),indent=2));return
    if a.vault is None:p.error("--vault required")
    if a.cmd in ("import","remember","correct","forget","train-adapter","delete-adapter") and not a.approve:p.error("explicit --approve required")
    pw=getpass.getpass("Local vault passphrase: ")
    if a.cmd=="init" and pw!=getpass.getpass("Confirm passphrase: "):p.error("passphrases differ")
    with Vault(a.vault,pw,create=a.cmd=="init") as v:
        if a.cmd=="init":out={"created":True,"local_only":True}
        elif a.cmd=="remember":out=v.ingest(sys.stdin.read(8*1024*1024+1),project=a.project,source=a.source,kind=a.kind,sensitivity=a.sensitivity,retention=a.retention,approved=True)
        elif a.cmd=="import":out=ingest_file(v,a.file,project=a.project,sensitivity=a.sensitivity,retention=a.retention,approved=True)
        elif a.cmd=="correct":out=v.ingest(sys.stdin.read(8*1024*1024+1),project=a.project,source=a.source,kind="correction",approved=True,supersedes=a.record)
        elif a.cmd=="forget":out=v.forget(a.record,project=a.project,approved=True)
        elif a.cmd=="stats":out=v.stats(a.project)
        elif a.cmd=="purge-expired":out=v.purge_expired()
        elif a.cmd=="recall":
            tok=AuroBPETokenizer.load(a.tokenizer) if a.tokenizer else None
            out=v.retrieve(a.query,project=a.project,tokenizer=tok,token_budget=a.budget,allowed_sensitivity=("public","internal","confidential","restricted") if a.allow_restricted else ("public","internal","confidential"))
        else:
            from auro_foundry.generation import load_model
            from auro_foundry.training import _sha256_file
            import torch
            torch.set_num_threads(a.threads)
            if not a.checkpoint:p.error("--checkpoint required")
            if a.cmd=="train-adapter":
                from local_adapter import train
                # Approved path only; reject final symlink, binary or huge file.
                fd=os.open(a.approved_pairs,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
                import stat
                with os.fdopen(fd,"rb") as f:
                    st=os.fstat(f.fileno())
                    if not stat.S_ISREG(st.st_mode) or st.st_size>128*1024 or st.st_nlink!=1:raise ValueError("unsafe training-pairs file")
                    rows=[json.loads(l) for l in f.read(128*1024+1).decode("utf8").splitlines() if l.strip()]
                out=train(v,a.checkpoint,rows,project=a.project,approved=True,steps=a.steps,resume=a.continue_adapter)
            elif a.cmd=="delete-adapter":out={"deleted":v.delete_adapter(project=a.project,checkpoint_hash=_sha256_file(a.checkpoint),approved=True)}
            else:
                from private_runtime import ask
                out=ask(v,a.checkpoint,a.question,project=a.project,budget=a.budget,draft=a.draft,personalized=a.adapter)
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
