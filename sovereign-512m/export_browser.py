"""Export exact FP16 tensor bits from a pinned native checkpoint (no optimizer/pickle in browser).
The browser validates the entire binary against the exported release digest before deserializing.
"""
import argparse, hashlib, json, struct
from pathlib import Path
import torch
from auro_foundry.config import ModelConfig
from auro_foundry.tokenizer import AuroBPETokenizer
from auro_foundry.training import _sha256_file
def export(src, out, expected):
 source=_sha256_file(src)
 if source!=expected:raise ValueError("source checkpoint SHA256 mismatch")
 obj=torch.load(src,weights_only=True,mmap=True,map_location='cpu')
 c=ModelConfig.from_dict(obj['model_config']);t=AuroBPETokenizer.load(src.parent/'tokenizer.json')
 if not c.tie_word_embeddings or c.bias or t.vocab_size!=c.vocab_size or not t.canonical:raise ValueError("unsupported browser architecture")
 if obj.get('evidence',{}).get('tokenizer_sha256')!=t.digest():raise ValueError("tokenizer provenance mismatch")
 tensors=[];off=0;state=obj['model']
 if not torch.equal(state['lm_head.weight'],state['token_embedding.weight']):raise ValueError("tied embeddings mismatch")
 for name,w in state.items():
  if name=='lm_head.weight':continue
  if w.dtype!=torch.float16 or not torch.isfinite(w).all():raise ValueError(f"expected finite FP16: {name}")
  tensors.append({'name':name,'shape':list(w.shape),'offset':off,'bytes':w.numel()*2});off+=w.numel()*2
 if off!=c.estimated_parameters()*2:raise ValueError('parameter count mismatch')
 header={'schema':'auro.browser-fp16.v1','checkpoint_sha256':source,'tokenizer_sha256':t.digest(),'model_config':c.to_dict(),'tokenizer':json.loads((src.parent/'tokenizer.json').read_text()),'tensors':tensors,'payload_bytes':off}
 raw=json.dumps(header,separators=(',',':'),ensure_ascii=False).encode();pad=(-len(raw))%4
 out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('wb') as f:
  f.write(b'AUROFP16');f.write(struct.pack('<I',len(raw)+pad));f.write(raw+b' '*pad)
  for desc in tensors:f.write(state[desc['name']].contiguous().numpy().astype('<f2',copy=False).tobytes())
 digest=_sha256_file(out)
 return {'schema':header['schema'],'model_id':c.model_id,'parameters':c.estimated_parameters(),'checkpoint_sha256':source,'tokenizer_sha256':t.digest(),'artifact_sha256':digest,'artifact_bytes':out.stat().st_size,'file':out.name,'format':'FP16 storage / FP32 browser CPU; no quantization beyond original FP16 checkpoint'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4)
 result=export(a.checkpoint,a.output,a.sha256);a.receipt.write_text(json.dumps(result,indent=2));print(json.dumps(result))
