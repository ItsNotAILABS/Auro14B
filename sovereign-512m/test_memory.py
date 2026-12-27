"""Offline test fixtures; never ingest personal user data during certification."""
import tempfile,json,time,os,hashlib,sqlite3
from pathlib import Path
from private_memory import Vault,ingest_file
from finance_math import calculate
from auro_foundry.tokenizer import AuroBPETokenizer
import argparse
p=argparse.ArgumentParser();p.add_argument("--tokenizer",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
tok=AuroBPETokenizer.load(a.tokenizer);checks=[]
def denied(fn):
    try:fn()
    except (ValueError,PermissionError,sqlite3.Error):return
    raise AssertionError("expected rejection")
with tempfile.TemporaryDirectory() as d:
    d=Path(d);v1=d/"one.db";v2=d/"two.db";pw="synthetic-passphrase-user-one";pw2="synthetic-passphrase-user-two"
    text="Fictional ACME treasury authorization limit is 28742 units. The reserve is tracked in a separate ledger."
    with Vault(v1,pw,create=True) as v:
        denied(lambda:v.ingest(text,project="treasury",source="private.txt"))
        denied(lambda:v.ingest("password: syntheticcredential123",project="treasury",source="bad.txt",approved=True))
        r=v.ingest(text,project="treasury",source="approved-fixture.txt",approved=True,retention="durable")
        assert v.ingest(text,project="treasury",source="approved-fixture.txt",approved=True,retention="durable")["deduplicated"]==1
        assert not v.retrieve("ACME authorization limit",project="other",tokenizer=tok)["items"]
        v.ingest("Restricted test internal limit 99841 units.",project="treasury",source="restricted.txt",approved=True,sensitivity="restricted")
        assert not v.retrieve("99841",project="treasury",tokenizer=tok)["items"]
        assert v.retrieve("99841",project="treasury",tokenizer=tok,allowed_sensitivity=("restricted",))["items"]
        pack=v.retrieve("What is ACME treasury authorization limit?",project="treasury",tokenizer=tok,token_budget=180)
        assert "28742" in pack["context"] and pack["injected_tokens"]==len(tok.encode(pack["context"]))<=180
        item=pack["items"][0];assert item["text"]==text[item["start_char"]:item["end_char"]];assert item["source_sha256"]==hashlib.sha256(text.encode()).hexdigest()
        assert v.load_adapter(project="treasury",checkpoint_hash="a"*64) is None
        v.store_adapter(b"synthetic-adapter",project="treasury",checkpoint_hash="a"*64,approved=True)
        assert v.load_adapter(project="treasury",checkpoint_hash="a"*64)==b"synthetic-adapter"
        assert v.load_adapter(project="other",checkpoint_hash="a"*64) is None
        assert v.load_adapter(project="treasury",checkpoint_hash="b"*64) is None
        assert v.delete_adapter(project="treasury",checkpoint_hash="a"*64,approved=True)==1
        checks += ["explicit write consent","secret scan","deduplication","project isolation","sensitivity filter","source offsets/hash","exact token budget","adapter identity/scope/delete"]
    assert b"28742" not in v1.read_bytes() and b"approved-fixture.txt" not in v1.read_bytes() and b"synthetic-adapter" not in v1.read_bytes()
    denied(lambda:Vault(v1,pw2));checks+=["no fixture plaintext in database bytes","wrong-password denial"]
    with Vault(v2,pw2,create=True) as v:
        v.ingest("Fictional ACME authorization limit is 11111 units.",project="treasury",source="other.txt",approved=True)
        assert "11111" in v.retrieve("ACME authorization limit",project="treasury",tokenizer=tok)["context"]
        assert "28742" not in v.retrieve("ACME authorization limit",project="treasury",tokenizer=tok)["context"]
    with Vault(v1,pw) as v:
        assert "28742" in v.retrieve("ACME authorization limit",project="treasury",tokenizer=tok)["context"]
        assert v.forget(r["record_ids"][0],project="other",approved=True)["deleted"]==0
        assert v.forget(r["record_ids"][0],project="treasury",approved=True)["deleted"]==1
        assert "28742" not in v.retrieve("ACME authorization limit",project="treasury",tokenizer=tok)["context"]
        assert v.verify_audit()["authenticated"]
    checks+=["independent user keys","cold reopen","project-safe forgetting","authenticated audit"]
    # Large logical knowledge fixture; test with actual tokenization of the injected pack.
    large=d/"large.db";phrases=[]
    for i in range(3500):
        phrases.append(f"Fictional ledger record {i}: inventory reconciliation and service reliability; phase {i%37}; no real financial activity. "*4+"\n")
    corpus="".join(phrases)+"\nRare project marker XANTHOS-ORCHID is associated with synthetic invoice 642519.\n"
    with Vault(large,pw,create=True) as v:
        start=time.monotonic();i=v.ingest(corpus,project="lab",source="generated-scale-fixture.txt",approved=True);ingest_s=time.monotonic()-start
        times=[]
        for k in range(8):
            start=time.monotonic();pack=v.retrieve("XANTHOS ORCHID invoice",project="lab",tokenizer=tok,token_budget=240);times.append((time.monotonic()-start)*1e3)
        assert pack["injected_tokens"]==len(tok.encode(pack["context"]))<=240
        assert "642519" in pack["context"]
        stats=v.stats("lab")
    checks+=["large encrypted logical store","bounded exact-token recall"]
    # Tamper with audit row, reopen must fail.
    db=sqlite3.connect(v1);db.execute("UPDATE audit SET body=? WHERE seq=1",(b'{}',));db.commit();db.close();denied(lambda:Vault(v1,pw));checks+=["audit tamper rejection"]
maths=[("present_value",{"future_value":110,"rate":".1","periods":1},"100"),("future_value",{"present_value":100,"rate":".1","periods":2},"121"),("npv",{"cash_flows":[-100,110],"rate":".1"},"0"),("wacc",{"debt_weight":".4","debt_cost":".05","equity_cost":".1","tax_rate":".25"},"0.075"),("expected_credit_loss",{"exposure":10000,"pd":".02","lgd":".5"},"100"),("gross_margin",{"revenue":100,"cost":60},"0.4"),("equity",{"assets":1200,"liabilities":700},"500"),("pnl_before_fees",{"purchase":100,"sale":120},"20"),("simple_interest",{"principal":100,"rate":".05","periods":2},"10"),("duration_estimate",{"modified_duration":5,"yield_change":".01"},"-0.05"),("spread_bps",{"bid":99,"ask":101},"200"),("fx_conversion",{"amount":100,"fee":1,"quote_per_base":2},"198")]
for op,x,y in maths:assert calculate(op,x)["value"]==y,(op,calculate(op,x),y)
denied(lambda:calculate("shell",{}));denied(lambda:calculate("npv",{"cash_flows":[1],"rate":-1}));checks+=["12 deterministic finance calculation fixtures","unknown/invalid calculator denial"]
report={"schema":"auro.private-memory.evidence.v1","status":"pass","checks":checks,"count":len(checks),"synthetic_only":True,"scale":{"input_bytes":len(corpus.encode()),"records":stats["records"],"encrypted_bytes":stats["ciphertext_bytes"],"ingest_seconds":round(ingest_s,3),"median_recall_ms":round(sorted(times)[len(times)//2],3),"dense_injected_tokens":pack["injected_tokens"],"budget":240,"rare_marker_retrieved":True},"calculator_cases":len(maths),"limits":"Local POSIX test. Blind term index leaks frequencies; no OS compromise resistance, remote deployment, or complete secret detection. No user actual data."}
a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
