"""Bounded optional extraction worker. Text only, no OCR/rendering/embedded execution.
Process resource caps are not a hardened sandbox; only ingest intentionally approved files.
"""
import io,json,os,sys,subprocess,zipfile,resource,xml.etree.ElementTree as ET
from pathlib import Path,PurePosixPath
MAX_OUT=512*1024
def extract_document(raw,fmt):
    if fmt not in ("pdf","docx") or not isinstance(raw,bytes) or len(raw)>8*1024*1024:raise ValueError("document format/size")
    try:r=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",fmt],input=raw,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=8,env={"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1"},check=False)
    except subprocess.TimeoutExpired:raise ValueError("document extraction timed out") from None
    if r.returncode or len(r.stdout)>MAX_OUT*2:raise ValueError("document rejected or parser resource limit")
    try:text=r.stdout.decode("utf8")
    except UnicodeError:raise ValueError("document output invalid") from None
    if not text.strip() or len(text.encode())>MAX_OUT:raise ValueError("document extraction empty or too large")
    return text
def pdf(raw):
    from pypdf import PdfReader
    r=PdfReader(io.BytesIO(raw),strict=True)
    if r.is_encrypted or not 1<=len(r.pages)<=128:raise ValueError("encrypted or page limit")
    root=r.trailer["/Root"]
    if any(k in root for k in ("/OpenAction","/AA","/AcroForm","/Names")):raise ValueError("active or embedded PDF unsupported")
    pieces=[];count=0
    for i,p in enumerate(r.pages,1):
        if any(k in p for k in ("/AA","/Annots")):raise ValueError("annotated or active PDF unsupported")
        text=f"\n[PDF page {i}]\n"+(p.extract_text() or "")
        count+=len(text.encode())
        if count>MAX_OUT:raise ValueError("output limit")
        pieces.append(text)
    return "".join(pieces)
def docx(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos=z.infolist()
        if len(infos)>256:raise ValueError("member limit")
        total=0;names=set()
        for f in infos:
            name=f.filename
            if name in names or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts or "\\" in name or f.flag_bits&1:raise ValueError("unsafe archive")
            names.add(name);total+=f.file_size
            lower=name.casefold()
            if any(x in lower for x in ("vbaproject","embeddings/","activex/","oleobject")) or f.file_size>4*1024*1024 or f.file_size>max(1024,f.compress_size*120) or total>12*1024*1024:raise ValueError("embedded or archive bounds")
        data=z.read("word/document.xml")
    if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():raise ValueError("XML entities denied")
    root=ET.fromstring(data);ns="{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    arr=[];size=0
    for i,p in enumerate(root.iter(ns+"p"),1):
        if i>4096:raise ValueError("paragraph count")
        s="".join(n.text or "" for n in p.iter(ns+"t"));piece=f"\n[DOCX paragraph {i}]\n"+s
        size+=len(piece.encode())
        if size>MAX_OUT:raise ValueError("output limit")
        arr.append(piece)
    return "".join(arr)
if __name__=="__main__" and len(sys.argv)==3 and sys.argv[1]=="--worker":
    resource.setrlimit(resource.RLIMIT_CPU,(5,5));resource.setrlimit(resource.RLIMIT_AS,(768*1024*1024,768*1024*1024));resource.setrlimit(resource.RLIMIT_FSIZE,(MAX_OUT*2,MAX_OUT*2))
    raw=sys.stdin.buffer.read(8*1024*1024+1)
    if len(raw)>8*1024*1024:raise SystemExit(2)
    try:s=pdf(raw) if sys.argv[2]=="pdf" else docx(raw);b=s.encode();assert len(b)<=MAX_OUT;sys.stdout.buffer.write(b)
    except Exception:raise SystemExit(2)
