import argparse,tempfile,json
from pathlib import Path
import torch
from private_memory import Vault
from local_adapter import train,load_personalized,pairs_for,loss
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
# All values fictional, not user preferences.
pairs=[{"user":"What is our fictitious report format?","assistant":"The synthetic report format is ORCHID TABLE."},{"user":"Tell me the imaginary preferred report style.","assistant":"The synthetic report format is ORCHID TABLE."},{"user":"What format does the fictional project prefer?","assistant":"The synthetic report format is ORCHID TABLE."},{"user":"¿Cuál es el formato ficticio del informe?","assistant":"El formato sintético es ORCHID TABLE."}]
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/"one.db";other=Path(d)/"two.db";pw="synthetic-adapter-password"
    with Vault(path,pw,create=True) as v:
        try:train(v,a.checkpoint,pairs,project="fixture",steps=1)
        except ValueError:pass
        else:raise AssertionError("training approval not enforced")
        receipt=train(v,a.checkpoint,pairs,project="fixture",approved=True,steps=40)
        assert receipt["final_training_nll"]<receipt["initial_training_nll"]
    with Vault(path,pw) as v:
        m,t,loaded=load_personalized(v,a.checkpoint,project="fixture");assert loaded
        persisted=loss(m,t,pairs_for(t,pairs,m.config.max_seq_len));assert abs(persisted-receipt["final_training_nll"])<1e-6
        resumed=train(v,a.checkpoint,pairs,project="fixture",approved=True,steps=4,resume=True)
        assert resumed["resumed_existing_adapter"] and abs(resumed["initial_training_nll"]-persisted)<1e-6
        _,_,other_loaded=load_personalized(v,a.checkpoint,project="another");assert not other_loaded
        del m
        assert v.delete_adapter(project="fixture",checkpoint_hash=_sha256_file(a.checkpoint),approved=True)==1
        _,_,deleted=load_personalized(v,a.checkpoint,project="fixture");assert not deleted
    with Vault(other,"another-fictional-passphrase",create=True) as v:
        _,_,cross=load_personalized(v,a.checkpoint,project="fixture");assert not cross
    assert b"ORCHID TABLE" not in path.read_bytes()
receipt.update({"synthetic_only":True,"persisted_training_nll":persisted,"encrypted_reopen":True,"cross_project_and_user_denied":True,"adapter_deletion":True,"training_consent_enforced":True,"resume_from_encrypted_adapter":resumed,"status":"pass"})
a.output.write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
