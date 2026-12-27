import tempfile,json,hashlib,argparse,io,zipfile
from pathlib import Path
from private_memory import Vault,ingest_file
from auro_foundry.tokenizer import AuroBPETokenizer
from reportlab.pdfgen import canvas
from docx import Document
p=argparse.ArgumentParser();p.add_argument("--tokenizer",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
t=AuroBPETokenizer.load(a.tokenizer)
with tempfile.TemporaryDirectory() as td:
 d=Path(td);f=d/"fixture.pdf";c=canvas.Canvas(str(f));c.drawString(72,720,"Fictional PDF project marker ETHEREAL OAK 73914.");c.showPage();c.save()
 g=d/"fixture.docx";doc=Document();doc.add_paragraph("Fictional DOCX project marker CASCADE ELM 72816.");doc.save(g)
 with Vault(d/"vault.db","fictional-document-passphrase",create=True) as v:
  for path,q,answer in ((f,"ETHEREAL OAK","73914"),(g,"CASCADE ELM","72816")):
   r=ingest_file(v,path,project="documents",approved=True)
   assert r["source_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
   result=v.retrieve(q,project="documents",tokenizer=t,token_budget=200)
   assert answer in result["context"],result["context"]
   assert result["items"][0]["offset_basis"]=="extracted_document_text"
  record=v.ingest("Fictional incorrect invoicing code is MARS-123.",project="documents",source="fixture",approved=True)["record_ids"][0]
  try:v.ingest("Fictional corrected invoicing code is MARS-456.",project="other",source="fixture",approved=True,kind="correction",supersedes=record)
  except ValueError:pass
  else:raise AssertionError("cross-project correction accepted")
  v.ingest("Fictional corrected invoicing code is MARS-456.",project="documents",source="fixture",approved=True,kind="correction",supersedes=record)
  result=v.retrieve("invoicing code",project="documents",tokenizer=t)
  assert "MARS-456" in result["context"] and "MARS-123" not in result["context"]
  bad=d/"bad.docx"
  with zipfile.ZipFile(bad,"w") as z:z.writestr("../escape","danger")
  try:ingest_file(v,bad,project="documents",approved=True)
  except ValueError:pass
  else:raise AssertionError("traversal accepted")
report={"schema":"auro.document-fixture.v1","synthetic_only":True,"status":"pass","checks":["generated PDF source hash and page evidence","generated DOCX source hash and paragraph evidence","atomic scoped correction replacing obsolete memory","cross-project correction denied","hostile DOCX member traversal denied"],"limits":"Text extraction only; no OCR, no visual fidelity, resource-limited worker is not a hardened sandbox."}
a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
