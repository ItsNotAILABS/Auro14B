"""Local-only sovereign model storage and bounded inference orchestration.

No external model provider, signing, wallet, tools or network client.
Checkpoint and tokenizer identity verified on install and every cold start.
"""
from __future__ import annotations
from concurrent.futures import Future, TimeoutError as FutureTimeout
from pathlib import Path
import argparse, contextlib, hashlib, json, os, queue, re, shutil, tempfile, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from auro_foundry.tokenizer import AuroBPETokenizer
from chat_sft import prefix
HEX=re.compile(r"^[0-9a-f]{64}$")
def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".tmp-",dir=path.parent)
    try:
        with os.fdopen(fd,"w") as f:json.dump(obj,f,sort_keys=True,indent=2);f.write("\n");f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        with contextlib.suppress(FileNotFoundError):os.unlink(tmp)
class ModelStore:
    def __init__(self,root):self.root=Path(root).resolve();self.objects=self.root/"objects";self.objects.mkdir(parents=True,exist_ok=True)
    def verify(self,digest):
        if not isinstance(digest,str) or not HEX.fullmatch(digest):raise ValueError("invalid model identity")
        root=self.objects/digest;mf=json.loads((root/"manifest.json").read_text())
        if mf["checkpoint_sha256"]!=digest or _sha256_file(root/"model.pt")!=digest:raise ValueError("checkpoint integrity failure")
        if _sha256_file(root/"tokenizer.json")!=mf["tokenizer_file_sha256"]:raise ValueError("tokenizer file integrity failure")
        if AuroBPETokenizer.load(root/"tokenizer.json").digest()!=mf["tokenizer_sha256"]:raise ValueError("tokenizer semantic integrity failure")
        return root,mf
    def install(self,checkpoint,tokenizer=None):
        ck=Path(checkpoint).resolve();tok=Path(tokenizer).resolve() if tokenizer else ck.parent/"tokenizer.json"
        h=_sha256_file(ck);side=ck.with_suffix(ck.suffix+".sha256")
        if not side.is_file() or side.read_text().strip()!=h:raise ValueError("checkpoint sidecar required and must match")
        if (self.objects/h).exists():self.verify(h);return h
        temp=Path(tempfile.mkdtemp(prefix=".install-",dir=self.objects))
        try:
            shutil.copyfile(ck,temp/"model.pt");shutil.copyfile(tok,temp/"tokenizer.json")
            assert _sha256_file(temp/"model.pt")==h
            (temp/"model.pt.sha256").write_text(h+"\n")
            m,t,meta,dev=load_model(temp/"model.pt","cpu")
            manifest={"schema":"medina.sovereign.model.v1","checkpoint_sha256":h,"tokenizer_file_sha256":_sha256_file(temp/"tokenizer.json"),"tokenizer_sha256":t.digest(),"model_id":meta["model_id"],"parameters":meta["parameters"],"max_seq_len":m.config.max_seq_len,"step":meta["step"],"tokens_seen_this_stage":meta["tokens_seen"]}
            del m
            for f in ("model.pt","model.pt.sha256","tokenizer.json"):
                with (temp/f).open("rb") as fh:os.fsync(fh.fileno())
            atomic_json(temp/"manifest.json",manifest)
            try:os.rename(temp,self.objects/h)
            except OSError:
                if not (self.objects/h).exists():raise
            self.verify(h)
            return h
        finally:
            if temp.exists():shutil.rmtree(temp)
    def activate(self,h):
        _,mf=self.verify(h);atomic_json(self.root/"active.json",{"checkpoint_sha256":h,"model_id":mf["model_id"]})
    def active(self):
        ptr=json.loads((self.root/"active.json").read_text())
        return self.verify(ptr["checkpoint_sha256"])
class Runtime:
    def __init__(self,store,max_batch=8,queue_limit=32,coalesce_ms=4,receipt_log=True):
        if not 1<=max_batch<=8 or not 1<=queue_limit<=128 or not 0<=coalesce_ms<=25:raise ValueError("invalid scheduler limits")
        self.store=store;root,self.manifest=store.active();self.model,self.tok,self.meta,self.device=load_model(root/"model.pt","cpu")
        self.max_batch=max_batch;self.coalesce=coalesce_ms/1000.;self.jobs=queue.Queue(queue_limit);self.stop=threading.Event();self.log_lock=threading.Lock();self.receipt_log=receipt_log
        self.thread=threading.Thread(target=self._worker,name="sovereign-decode",daemon=True);self.thread.start()
    def _tokens(self,q,budget):
        if not isinstance(q,str) or not q.strip() or len(q.encode())>8192:raise ValueError("invalid question")
        if type(budget) is not int or not 1<=budget<=128:raise ValueError("invalid generation budget")
        ids=prefix(self.tok,q)
        if len(ids)+budget>self.model.config.max_seq_len:raise ValueError("context budget exceeded")
        return ids
    def infer(self,q,budget=64,timeout=45):
        if self.stop.is_set():raise RuntimeError("runtime closed")
        ids=self._tokens(q,budget);f=Future();job=(uuid.uuid4().hex,ids,budget,time.monotonic(),f)
        self.jobs.put_nowait(job)
        try:return f.result(timeout)
        except FutureTimeout:f.cancel();raise
    def _serial(self,ids,budget):
        x=torch.tensor([ids],device=self.device);out=self.model.generate(x,max_new_tokens=budget,temperature=0,top_k=None,top_p=None,repetition_penalty=1.0,eos_token_id=self.tok.eos_id)
        return out[0,len(ids):].tolist()
    def _worker(self):
        while not self.stop.is_set() or not self.jobs.empty():
            try:first=self.jobs.get(timeout=.1)
            except queue.Empty:continue
            group=[first];deadline=time.monotonic()+self.coalesce
            while len(group)<self.max_batch:
                remaining=deadline-time.monotonic()
                if remaining<=0:break
                try:group.append(self.jobs.get(timeout=remaining))
                except queue.Empty:break
            live=[j for j in group if j[-1].set_running_or_notify_cancel()]
            try:
                if not live:continue
                start=time.monotonic()
                with torch.inference_mode():
                    if len(live)>1 and hasattr(self.model,"generate_many_greedy"):
                        outs=self.model.generate_many_greedy([j[1] for j in live],max_new_tokens=[j[2] for j in live],eos_token_id=self.tok.eos_id,pad_token_id=self.tok.pad_id,max_batch_size=self.max_batch)
                        backend="bounded-batch-dispatch"
                    else:
                        outs=[self._serial(j[1],j[2]) for j in live];backend="serial-cache"
                assert len(outs)==len(live)
                for job,tokens in zip(live,outs):
                    rid,ids,budget,queued,f=job
                    receipt={"schema":"medina.sovereign.inference.v1","request_id":rid,"checkpoint_sha256":self.manifest["checkpoint_sha256"],"tokenizer_sha256":self.manifest["tokenizer_sha256"],"prompt_tokens":len(ids),"generated_tokens":len(tokens),"budget":budget,"batch_requests":len(live),"backend":backend,"batch_compute_ms":round((time.monotonic()-start)*1000,3),"latency_ms":round((time.monotonic()-queued)*1000,3),"execution":False,"experimental":True}
                    if self.receipt_log:
                        with self.log_lock,(self.store.root/"receipts.jsonl").open("a",encoding="utf8") as fh:fh.write(json.dumps(receipt)+"\n");fh.flush();os.fsync(fh.fileno())
                    f.set_result({"text":self.tok.decode(tokens),"tokens":tokens,"receipt":receipt})
            except Exception as e:
                for j in live:
                    if not j[-1].done():j[-1].set_exception(e)
            finally:
                for _ in group:self.jobs.task_done()
    def close(self):
        self.stop.set();self.thread.join(timeout=60)
        if self.thread.is_alive():raise RuntimeError("decode worker failed to drain")
def handler(rt):
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data):
            raw=json.dumps(data,ensure_ascii=False).encode();self.send_response(status);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(raw)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            if self.path=="/health":return self.reply(200,{"status":"ok","model":rt.manifest,"backend":"local-native","execution":False})
            if self.path=="/v1/models":return self.reply(200,{"object":"list","data":[rt.manifest]})
            self.reply(404,{"error":"not found"})
        def do_POST(self):
            if self.path!="/v1/chat/completions":return self.reply(404,{"error":"no execution routes"})
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=8192:raise ValueError("invalid body size")
                body=json.loads(self.rfile.read(length))
                if not isinstance(body,dict) or set(body)-{"messages","max_tokens","model","temperature"}:raise ValueError("unsupported fields; no tools")
                if body.get("temperature",0)!=0:raise ValueError("only deterministic greedy generation")
                if "model" in body and body["model"]!=rt.manifest["model_id"]:raise ValueError("unknown model")
                msgs=body.get("messages")
                if not isinstance(msgs,list) or len(msgs)!=1 or not isinstance(msgs[0],dict) or set(msgs[0])!={"role","content"} or msgs[0]["role"]!="user":raise ValueError("single user message required")
                result=rt.infer(msgs[0]["content"],body.get("max_tokens",64))
                self.reply(200,{"object":"chat.completion","model":rt.manifest["model_id"],"experimental":True,"execution":False,"choices":[{"index":0,"message":{"role":"assistant","content":result["text"]}}],"receipt":result["receipt"]})
            except (ValueError,TypeError,KeyError,json.JSONDecodeError) as e:self.reply(400,{"error":str(e)})
            except queue.Full:self.reply(429,{"error":"queue full"})
            except FutureTimeout:self.reply(503,{"error":"inference timeout"})
            except Exception:self.reply(500,{"error":"inference failed"})
        def log_message(self,*args):pass
    return Handler
def main():
    p=argparse.ArgumentParser();p.add_argument("--store",type=Path,default=Path("sovereign-store"));p.add_argument("--threads",type=int,default=2);sub=p.add_subparsers(dest="cmd",required=True)
    i=sub.add_parser("install");i.add_argument("--checkpoint",type=Path,required=True);i.add_argument("--activate",action="store_true")
    a=sub.add_parser("activate");a.add_argument("digest")
    q=sub.add_parser("ask");q.add_argument("question");q.add_argument("--tokens",type=int,default=48)
    s=sub.add_parser("serve");s.add_argument("--port",type=int,default=8090)
    args=p.parse_args();torch.set_num_threads(args.threads);store=ModelStore(args.store)
    if args.cmd=="install":
        h=store.install(args.checkpoint)
        if args.activate:store.activate(h)
        print(json.dumps({"checkpoint_sha256":h,"activated":args.activate}));return
    if args.cmd=="activate":store.activate(args.digest);return
    rt=Runtime(store)
    try:
        if args.cmd=="ask":print(json.dumps(rt.infer(args.question,args.tokens),ensure_ascii=False,indent=2))
        else:
            server=ThreadingHTTPServer(("127.0.0.1",args.port),handler(rt))
            print(f"Native experimental API http://127.0.0.1:{args.port}",flush=True)
            try:server.serve_forever()
            except KeyboardInterrupt:pass
            finally:server.server_close()
    finally:rt.close()
if __name__=="__main__":main()
