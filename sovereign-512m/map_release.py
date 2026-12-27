"""Generate offsets for a pinned private ZIP. Publish layout only, never tensor data."""
import hashlib,json,mmap,struct,sys,zipfile
from pathlib import Path
import torch
from delegation import ROOT,PINS,_sha256_file
base=Path(sys.argv[1])
manifest=json.loads((base/'AURO-512M-Continual-v6-FP16-manifest.json').read_text())
for name,(folder,digest) in PINS.items():
    archive=base/(manifest['archive'] if name=='auro' else 'NOVA-MINI-25M-Recovery-v1.zip')
    sha=_sha256_file(archive)
    assert sha==('3e8c51e92521b0ae77de3080693569409a380bb6264205052dd07fbb838f25ae' if name=='auro' else '8ed639365721cf0b39e15c7147a14ff9eb46b126f3f38d26cf106c15ea35ba62')
    path=ROOT/'runs'/folder/'final.pt'
    assert _sha256_file(path)==digest
    model=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
    state=model['model']
    zero=torch._C.PyTorchFileReader(str(path)).get_record_offset('data/0')
    layout=[]
    with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as view:
        for k,w in state.items():
            if k=='lm_head.weight':continue
            start=zero+w.data_ptr()-state['token_embedding.weight'].data_ptr()
            assert w.is_contiguous() and w.dtype==torch.float16 and view[start:start+w.numel()*2]==w.numpy().tobytes()
            layout.append([k,start,w.numel()])
    with zipfile.ZipFile(archive) as z,archive.open('rb') as f:
        def entry(key):
            info=z.getinfo('runs/'+folder+'/'+key)
            f.seek(info.header_offset+26)
            assert info.compress_type==8
            return [info.header_offset+30+sum(struct.unpack('<HH',f.read(4))),info.compress_size,info.file_size]
        desc=dict(config=model['model_config'],layout=sorted(layout,key=lambda r:r[1]),checkpoint_sha256=digest,artifact_sha256=sha,
          parts=manifest['parts'] if name=='auro' else [],size=archive.stat().st_size,weights=entry('final.pt'),tokenizer=entry('tokenizer.json'))
        assert hashlib.sha256(z.read('runs/'+folder+'/final.pt')).hexdigest()==digest
    (ROOT/'native-showcase/public'/f'{name}-layout.json').write_text(json.dumps(desc,separators=(',',':')))
