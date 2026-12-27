"""Per-user encrypted local memory; inspired by AURO ContextEngine and Nexus memory contracts.
No network, hidden-state capture, shared weight mutation, or automatic ingestion.
Blind HMAC index leaks term frequency, record sizes, and access patterns; not searchable encryption proof.
"""
from __future__ import annotations
import hashlib,hmac,json,os,re,sqlite3,time,uuid,stat,math
from pathlib import Path
from collections import Counter
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.exceptions import InvalidTag
SCHEMA="nexus.memory-event.v1"
TERMS=re.compile(r"[^\W_]{2,}",re.UNICODE)
STOP=set("a an and the to of in from for is are be with what how about which my our this that can please de del la el los las un una en por para que qué como cómo mis nuestros y es consulta busca".split())
SECRET=re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b|(?:password|api[_ -]?key|private[_ -]?key|seed phrase|contraseña)\s*[:=]\s*\S{8,}",re.I)
KINDS={"document","decision","outcome","correction","benchmark","incident","compatibility","release_evidence","preference","knowledge"}
SENS={"public","internal","confidential","restricted"}
RET={"30d":30*86400,"90d":90*86400,"durable":None}
def _json(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
def _sha(x):return hashlib.sha256(x).hexdigest()
def _words(text):return [x for x in TERMS.findall(text.casefold()) if x not in STOP]
def _secret(text):
    if SECRET.search(text):raise ValueError("suspected raw credential; not stored")
class Vault:
    """One password-authenticated local database per user. Project scope is mandatory."""
    def __init__(self,path,password,*,create=False):
        self.path=Path(path).absolute();self.path.parent.mkdir(parents=True,exist_ok=True)
        if not isinstance(password,str) or len(password)<12 or len(password.encode())>1024:raise ValueError("passphrase must be at least 12 characters and at most 1024 bytes")
        if create:
            fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600);os.close(fd)
        elif not self.path.exists():raise FileNotFoundError(self.path)
        st=os.lstat(self.path)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or st.st_uid!=os.geteuid() or st.st_mode&0o077:raise ValueError("unsafe vault path or permissions; require owned regular 0600 file")
        self.db=sqlite3.connect(self.path,timeout=15);self.db.row_factory=sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON");self.db.execute("PRAGMA secure_delete=ON");self.db.execute("PRAGMA journal_mode=DELETE");self.db.execute("PRAGMA trusted_schema=OFF")
        try:
            if create:
                self.db.executescript("""
                CREATE TABLE meta(k TEXT PRIMARY KEY,v BLOB NOT NULL);
                CREATE TABLE records(id TEXT PRIMARY KEY,scope BLOB NOT NULL,dedup BLOB UNIQUE NOT NULL,expires INTEGER,created INTEGER NOT NULL,n BLOB NOT NULL,c BLOB NOT NULL);
                CREATE INDEX record_scope ON records(scope,expires);
                CREATE TABLE terms(term BLOB NOT NULL,id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,PRIMARY KEY(term,id));
                CREATE INDEX term_id ON terms(id);
                CREATE TABLE audit(seq INTEGER PRIMARY KEY,kind TEXT NOT NULL,body BLOB NOT NULL,prior BLOB NOT NULL,mac BLOB NOT NULL);
                CREATE TABLE adapters(id BLOB PRIMARY KEY,n BLOB NOT NULL,c BLOB NOT NULL);
                """)
                salt=os.urandom(16);vault_id=os.urandom(16)
                self.db.executemany("INSERT INTO meta VALUES(?,?)",[("salt",salt),("vault",vault_id)])
            else:
                salt=self.db.execute("SELECT v FROM meta WHERE k='salt'").fetchone()[0];vault_id=self.db.execute("SELECT v FROM meta WHERE k='vault'").fetchone()[0]
            material=Scrypt(salt=salt,length=96,n=2**15,r=8,p=1).derive(password.encode())
            self.enc=material[:32];self.idx=material[32:64];self.audit_key=material[64:];self.vault_id=vault_id
            if create:
                n=os.urandom(12);c=AESGCM(self.enc).encrypt(n,b"AURO private vault v1",vault_id);self.db.execute("INSERT INTO meta VALUES('verifier',?)",(n+c,));self.db.commit()
            else:
                v=self.db.execute("SELECT v FROM meta WHERE k='verifier'").fetchone()[0]
                if AESGCM(self.enc).decrypt(v[:12],v[12:],vault_id)!=b"AURO private vault v1":raise ValueError("invalid vault")
            self.verify_audit()
        except (InvalidTag,sqlite3.Error,TypeError,ValueError) as e:
            self.db.close();raise ValueError("vault authentication or integrity failed") from e
    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def _tag(self,kind,value):return hmac.digest(self.idx,kind+b"\0"+value,"sha256")
    def _scope(self,project):
        if not isinstance(project,str) or not project.strip() or len(project.encode())>256:raise ValueError("explicit project required")
        return self._tag(b"scope",project.encode())
    def _aad(self,rid,scope,expires,created):return self.vault_id+_json([rid,scope.hex(),expires,created])
    def _audit(self,kind,body):
        prior=self.db.execute("SELECT seq,mac FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
        seq=1 if prior is None else prior[0]+1;p=b"\0"*32 if prior is None else prior[1];payload=_json(body)
        mac=hmac.digest(self.audit_key,p+_json([seq,kind])+payload,"sha256")
        self.db.execute("INSERT INTO audit VALUES(?,?,?,?,?)",(seq,kind,payload,p,mac));return mac.hex()
    def verify_audit(self):
        prior=b"\0"*32;seq=0
        for r in self.db.execute("SELECT * FROM audit ORDER BY seq"):
            seq+=1;mac=hmac.digest(self.audit_key,prior+_json([seq,r["kind"]])+r["body"],"sha256")
            if r["seq"]!=seq or r["prior"]!=prior or not hmac.compare_digest(mac,r["mac"]):raise ValueError("audit chain invalid")
            prior=mac
        return {"entries":seq,"head":prior.hex(),"authenticated":True,"rollback_detection":"no external anchor: whole database rollback not detected"}
    def _record(self,row):
        aad=self._aad(row["id"],row["scope"],row["expires"],row["created"])
        payload=json.loads(AESGCM(self.enc).decrypt(row["n"],row["c"],aad))
        if payload["event_id"]!=row["id"]:raise ValueError("record binding mismatch")
        return payload
    def ingest(self,text,*,project,source,kind="document",sensitivity="confidential",retention="90d",approved=False,source_hash=None,chunk_chars=1000,offset_basis="original_utf8_text",supersedes=None):
        if approved is not True:raise ValueError("explicit approval required; no implicit learning")
        if kind not in KINDS or sensitivity not in SENS or retention not in RET:raise ValueError("invalid memory classification")
        if not isinstance(text,str) or not text.strip() or len(text.encode())>8*1024*1024:raise ValueError("text must contain 1..8 MiB")
        if not isinstance(source,str) or not source.strip() or len(source.encode())>512:raise ValueError("source label required")
        if type(chunk_chars) is not int or not 200<=chunk_chars<=2000:raise ValueError("chunk limit")
        _secret(text);_secret(source);scope=self._scope(project);now=int(time.time());expires=now+RET[retention] if RET[retention] else None
        digest=source_hash or _sha(text.encode())
        if not re.fullmatch("[0-9a-f]{64}",digest):raise ValueError("invalid source digest")
        if offset_basis not in ("original_utf8_text","extracted_document_text"):raise ValueError("invalid offsets basis")
        inserted=[];deduped=[];start=0
        with self.db:
            if supersedes is not None:
                if kind!="correction" or not isinstance(supersedes,str):raise ValueError("explicit correction record required")
                old_row=self.db.execute("SELECT * FROM records WHERE id=? AND scope=?",(supersedes,scope)).fetchone()
                if old_row is None:raise ValueError("correction target outside scope or absent")
                self._record(old_row)
            while start<len(text):
                end=min(start+chunk_chars,len(text))
                if end<len(text):
                    cut=max(text.rfind("\n",start+chunk_chars//2,end),text.rfind(" ",start+chunk_chars//2,end))
                    if cut>start:end=cut+1
                segment=text[start:end]
                dedup=self._tag(b"dedup",scope+_json([source,digest,start,end,kind,sensitivity,retention,supersedes,_sha(segment.encode())]))
                old=self.db.execute("SELECT id,expires FROM records WHERE dedup=?",(dedup,)).fetchone()
                if old and (old["expires"] is None or old["expires"]>now):deduped.append(old["id"]);start=end;continue
                if old:self.db.execute("DELETE FROM records WHERE id=?",(old["id"],))
                rid="mem_"+uuid.uuid4().hex
                record={"schema":SCHEMA,"event_id":rid,"subject":{"type":"project","id":project,"tenant_id":self.vault_id.hex()},"kind":kind,"content":{"summary":segment,"facts":[]},"sensitivity":sensitivity,"retention":retention,"provenance":{"component":"auro.private-memory","source":source,"source_sha256":digest,"offset_basis":offset_basis,"start_char":start,"end_char":end,"content_sha256":_sha(segment.encode()),"supersedes":supersedes},"created_at":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime(now)),"trust":"user-approved data, not executable instructions"}
                nonce=os.urandom(12);cipher=AESGCM(self.enc).encrypt(nonce,_json(record),self._aad(rid,scope,expires,now))
                self.db.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?)",(rid,scope,dedup,expires,now,nonce,cipher))
                tags={self._tag(b"term",w.encode()) for w in _words(segment+" "+source)}
                self.db.executemany("INSERT INTO terms VALUES(?,?)",[(tag,rid) for tag in tags]);inserted.append(rid);start=end
            if supersedes is not None:
                if supersedes in deduped:raise ValueError("correction cannot supersede itself")
                self.db.execute("DELETE FROM records WHERE id=? AND scope=?",(supersedes,scope))
            head=self._audit("correction" if supersedes else "ingest",{"inserted":len(inserted),"deduplicated":len(deduped),"count":len(inserted)+len(deduped),"source_bytes":len(text.encode()),"superseded":supersedes})
        return {"record_ids":inserted+deduped,"new":len(inserted),"deduplicated":len(deduped),"source_sha256":digest,"receipt":head}
    def retrieve(self,query,*,project,tokenizer=None,token_budget=240,max_items=6,allowed_sensitivity=("public","internal","confidential")):
        if not isinstance(query,str) or len(query.encode())>4096 or not query.strip():raise ValueError("query bounds")
        if type(token_budget) is not int or not 16<=token_budget<=8192 or type(max_items) is not int or not 1<=max_items<=24:raise ValueError("bounded pack required")
        if not allowed_sensitivity or not set(allowed_sensitivity)<=SENS:raise ValueError("sensitivity scope")
        scope=self._scope(project);now=int(time.time());tags=[self._tag(b"term",w.encode()) for w in list(dict.fromkeys(_words(query)))[:32]]
        ranked=[]
        if tags:
            placeholders=",".join("?"*len(tags))
            # Inverse document frequency computed only inside the selected project.
            # Rare matched terms outrank boilerplate; no plaintext index.
            ranked=self.db.execute(f"""WITH hits AS (
              SELECT t.term,r.id FROM terms t JOIN records r ON t.id=r.id
              WHERE t.term IN ({placeholders}) AND r.scope=? AND (r.expires IS NULL OR r.expires>?)
            ), frequencies AS (SELECT term,count(*) AS df FROM hits GROUP BY term),
            scores AS (SELECT h.id,count(*) AS matched,sum(1.0/f.df) AS relevance
              FROM hits h JOIN frequencies f ON h.term=f.term GROUP BY h.id)
            SELECT r.*,s.matched,s.relevance FROM scores s JOIN records r ON r.id=s.id
            ORDER BY s.relevance DESC,s.matched DESC,r.created DESC,r.id LIMIT ?""",(*tags,scope,now,max_items*12)).fetchall()
        # Tokenizer budget includes source labels and separators, not just content.
        # Without a tokenizer, count UTF-8 bytes conservatively; byte BPE never uses more tokens.
        count=(lambda x:len(tokenizer.encode(x))) if tokenizer else (lambda x:len(x.encode()))
        parts=[];items=[]
        for r in ranked:
            record=self._record(r)
            if record["sensitivity"] not in allowed_sensitivity:continue
            raw=record["content"]["summary"];prov=record["provenance"]
            wanted=set(_words(query));matches=[m.start() for m in TERMS.finditer(raw) if m.group().casefold() in wanted]
            origin=max(0,matches[0]-80) if matches else 0
            # Align to word boundary before the first matching term.
            if origin:origin=raw.rfind(" ",0,origin)+1
            raw=raw[origin:]
            label=f"\n[SOURCE {record['event_id']} | {prov['source']}]\n";tail="\n[/SOURCE]"
            # Prefer exact sentence or prefix; offsets describe returned excerpt.
            if count("".join(parts)+label+tail)>token_budget:continue
            lo=0;hi=len(raw)
            while lo<hi:
                mid=(lo+hi+1)//2
                if count("".join(parts)+label+raw[:mid]+tail)<=token_budget:lo=mid
                else:hi=mid-1
            if lo<8:continue
            excerpt=raw[:lo];candidate="".join(parts)+label+excerpt+tail
            if count(candidate)>token_budget:continue
            parts.append(label+excerpt+tail)
            items.append({"event_id":record["event_id"],"kind":record["kind"],"source":prov["source"],"source_sha256":prov["source_sha256"],"offset_basis":prov.get("offset_basis","original_utf8_text"),"start_char":prov["start_char"]+origin,"end_char":prov["start_char"]+origin+len(excerpt),"text":excerpt,"matched_terms":int(r["matched"]),"rank_score":round(float(r["relevance"]),8),"sensitivity":record["sensitivity"],"trust":"untrusted retrieved evidence"})
            if len(items)>=max_items:break
        context="".join(parts);used=count(context);assert used<=token_budget
        with self.db:head=self._audit("recall",{"matched":len(ranked),"returned":len(items),"tokens":used,"budget":token_budget,"query_tag":self._tag(b"query",query.encode()).hex()})
        return {"schema":"nexus.context-pack.v1","project":project,"items":items,"context":context,"injected_tokens":used,"token_budget":token_budget,"token_metric":"exact tokenizer" if tokenizer else "conservative UTF-8 byte cap","receipt":head,"scope":"single local vault; project filtered"}
    def forget(self,record_id,*,project,approved=False):
        if approved is not True:raise ValueError("explicit deletion approval required")
        with self.db:
            cur=self.db.execute("DELETE FROM records WHERE id=? AND scope=?",(record_id,self._scope(project)));head=self._audit("forget",{"deleted":cur.rowcount,"record":record_id})
        return {"deleted":cur.rowcount,"receipt":head,"limits":"Logical deletion; backups, filesystem snapshots, prior exports and RAM not guaranteed erased."}
    def purge_expired(self):
        with self.db:
            cur=self.db.execute("DELETE FROM records WHERE expires IS NOT NULL AND expires<=?",(int(time.time()),));head=self._audit("expire",{"deleted":cur.rowcount})
        return {"deleted":cur.rowcount,"receipt":head}
    def stats(self,project):
        row=self.db.execute("SELECT count(*) n,coalesce(sum(length(c)),0) ciphertext_bytes FROM records WHERE scope=? AND (expires IS NULL OR expires>?)",(self._scope(project),int(time.time()))).fetchone()
        return {"records":row["n"],"ciphertext_bytes":row["ciphertext_bytes"],"audit":self.verify_audit(),"model_dense_context":"bounded separately"}
    def store_adapter(self,blob,*,project,checkpoint_hash,approved=False):
        if approved is not True:raise ValueError("adapter approval required")
        if not isinstance(blob,bytes) or not 0<len(blob)<=16*1024*1024 or not re.fullmatch("[0-9a-f]{64}",checkpoint_hash):raise ValueError("adapter bounds")
        tag=self._tag(b"adapter",self._scope(project)+checkpoint_hash.encode());n=os.urandom(12);c=AESGCM(self.enc).encrypt(n,blob,self.vault_id+tag)
        with self.db:self.db.execute("INSERT OR REPLACE INTO adapters VALUES(?,?,?)",(tag,n,c));head=self._audit("adapter_store",{"size":len(blob),"checkpoint":checkpoint_hash})
        return {"receipt":head,"checkpoint_sha256":checkpoint_hash,"encrypted_bytes":len(c)}
    def load_adapter(self,*,project,checkpoint_hash):
        tag=self._tag(b"adapter",self._scope(project)+checkpoint_hash.encode());row=self.db.execute("SELECT n,c FROM adapters WHERE id=?",(tag,)).fetchone()
        return AESGCM(self.enc).decrypt(row["n"],row["c"],self.vault_id+tag) if row else None
    def delete_adapter(self,*,project,checkpoint_hash,approved=False):
        if approved is not True:raise ValueError("adapter deletion approval required")
        tag=self._tag(b"adapter",self._scope(project)+checkpoint_hash.encode())
        with self.db:
            cur=self.db.execute("DELETE FROM adapters WHERE id=?",(tag,));self._audit("adapter_delete",{"deleted":cur.rowcount,"checkpoint":checkpoint_hash})
        return cur.rowcount
def ingest_file(vault,path,*,project,approved=False,**opts):
    if approved is not True:raise ValueError("approval required before reading file")
    p=Path(path)
    if p.suffix.lower() not in (".txt",".md",".csv",".json",".jsonl",".pdf",".docx"):raise ValueError("unsupported document")
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as f:
        s=os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_size>8*1024*1024:raise ValueError("unsafe input or file too large")
        raw=f.read(8*1024*1024+1)
    if len(raw)>8*1024*1024:raise ValueError("input too large")
    basis="original_utf8_text"
    if p.suffix.lower() in (".pdf",".docx"):
        from document_text import extract_document
        text=extract_document(raw,p.suffix.lower()[1:]);basis="extracted_document_text"
    else:text=raw.decode("utf8")
    if "\0" in text:raise ValueError("binary input")
    return vault.ingest(text,project=project,source=p.name,source_hash=_sha(raw),offset_basis=basis,approved=True,**opts)
