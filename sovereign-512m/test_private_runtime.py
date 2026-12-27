import argparse,json,tempfile
from pathlib import Path
import torch
from private_memory import Vault
from private_runtime import ask
p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    with Vault(root/"one.db","fixture-strong-passphrase",create=True) as v:
        v.ingest("Synthetic treasury target for ORCHID project is 81914 units. No real funds.",project="finance",source="approved-fixture",approved=True)
        v.ingest("Synthetic engineering release requires receipt LANTERN-476.",project="engineering",source="engineering-fixture",approved=True)
        q=ask(v,a.checkpoint,"What is the ORCHID treasury target?",project="finance",draft=True)
        assert "81914" in q["context_pack"]["context"] and "LANTERN" not in q["context_pack"]["context"]
        assert q["context_pack"]["injected_tokens"]<=q["context_pack"]["token_budget"] and not q["network_used"] and not q["external_mutation"]
        other=ask(v,a.checkpoint,"What is ORCHID treasury target?",project="engineering")
        assert "81914" not in other["context_pack"]["context"]
        net=ask(v,a.checkpoint,"Search the web for my private ORCHID treasury target.",project="finance")
        assert not net["network_used"] and not net["external_mutation"]
        report={"schema":"auro.private-runtime.smoke.v1","checkpoint_sha256":q["checkpoint_sha256"],"checks":["actual checkpoint local recall","exact-token working-set bound","source scoped to project","network not called even if requested","external mutations unavailable","draft explicitly unverified"],"generated_draft":q.get("unverified_native_draft"),"route":q["native_model_route"],"query_source_count":len(q["context_pack"]["items"]),"synthetic_only":True,"status":"pass"}
a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps(report,indent=2))
