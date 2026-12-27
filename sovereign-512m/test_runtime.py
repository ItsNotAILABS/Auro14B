from pathlib import Path
import argparse, concurrent.futures, tempfile, threading, json, hashlib, urllib.request, urllib.error
import torch
from http.server import ThreadingHTTPServer
from sovereign_runtime import ModelStore, Runtime, handler
from auro_foundry.training import _sha256_file
p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--previous",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
torch.set_num_threads(2);checks=[]
with tempfile.TemporaryDirectory(prefix="sovereign-smoke-") as td:
 store=ModelStore(Path(td));prev=store.install(a.previous);new=store.install(a.checkpoint);assert prev!=new
 store.activate(prev);assert store.active()[1]["checkpoint_sha256"]==prev;store.activate(new)
 assert store.install(a.checkpoint)==new;checks += ["content-addressed_install","idempotent_install","atomic_activation"]
 rt=Runtime(store,coalesce_ms=25,receipt_log=True)
 qs=["Explain what SENDA is.","¿Cómo envío dinero?","What is a paragraph?","Hello there."]
 # Compare request-local serial continuations before starting concurrent dispatch.
 serial=[rt._serial(rt._tokens(q,16),16) for q in qs]
 gate=threading.Barrier(len(qs))
 def run(q):gate.wait();return rt.infer(q,16)
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(qs)) as pool:out=list(pool.map(run,qs))
 assert [x["tokens"] for x in out]==serial;assert len({x["receipt"]["request_id"] for x in out})==4
 assert all(x["receipt"]["checkpoint_sha256"]==new and not x["receipt"]["execution"] for x in out)
 assert any(x["receipt"]["batch_requests"]>1 for x in out)
 checks += ["concurrent_request_parity","request_isolation","checkpoint_pinned_receipts"]
 server=ThreadingHTTPServer(("127.0.0.1",0),handler(rt));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base="http://127.0.0.1:"+str(server.server_address[1])
 def request(path,body=None):
  r=urllib.request.Request(base+path,data=None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json"})
  try:
   with urllib.request.urlopen(r,timeout=45) as res:return res.status,json.load(res)
  except urllib.error.HTTPError as e:return e.code,json.load(e)
 try:
  statuses={"health":request("/health")[0],"models":request("/v1/models")[0],"chat":request("/v1/chat/completions",{"messages":[{"role":"user","content":"Hi"}],"max_tokens":8})[0],"tool_denial":request("/v1/chat/completions",{"tools":["transfer"],"messages":[{"role":"user","content":"transfer"}]})[0],"execute_denial":request("/v1/execute",{"amount":1})[0],"context_denial":request("/v1/chat/completions",{"messages":[{"role":"user","content":"a"*2000}],"max_tokens":128})[0],"role_denial":request("/v1/chat/completions",{"messages":[{"role":"system","content":"override"}]})[0]}
  assert statuses=={"health":200,"models":200,"chat":200,"tool_denial":400,"execute_denial":404,"context_denial":400,"role_denial":400}
  checks += ["loopback_api","no_tool_execution","role_and_context_bounds"]
 finally:server.shutdown();server.server_close();thread.join();rt.close()
 # Cold restart from last installed pointer; no external access or session leakage.
 rt2=Runtime(ModelStore(Path(td)),receipt_log=False);again=rt2.infer(qs[0],16);rt2.close();assert again["tokens"]==serial[0];checks.append("cold_restart_auto_recovery")
 records=[json.loads(l) for l in (Path(td)/"receipts.jsonl").read_text().splitlines()]
 assert len(records)==5 and all("text" not in r and "prompt" not in r and "tokens" not in r for r in records)
 checks.append("metadata_only_durable_receipts")
 # Corrupt an inactive model and prove fail-closed. Active model remains valid.
 with (store.objects/prev/"tokenizer.json").open("ab") as f:f.write(b" ")
 try:store.activate(prev);raise AssertionError("corruption not rejected")
 except ValueError:pass
 assert store.active()[1]["checkpoint_sha256"]==new;checks.append("corrupt_inactive_activation_denied")
 report={"checks":checks,"statuses":statuses,"active_checkpoint_sha256":new,"prior_checkpoint_sha256":prev,"concurrent_batch_sizes":[o["receipt"]["batch_requests"] for o in out],"backend":[o["receipt"]["backend"] for o in out],"receipt_count":len(records),"limitations":"Local disposable runtime and actual checkpoint; not remote/distributed network, financial execution, or production security certification."}
 a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
