"""Closed local catalog: no arbitrary paths, URLs, or downloaded executable code."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CATALOG={
 'novamini-recovery-v1':('NOVA MINI 25.96M · recovery candidate','runs/novamini-recovery-v1/final.pt',25960960,'AURO-derived research alpha; not original JULY weights'),
 'continual-512m-v6':('AURO Sovereign 512M · v6 continual','runs/continual-512m-v6/final.pt',512024064,'CPU continual-training candidate; high RAM'),
 'finance-6m':('AURO Finance 6.7M · original','runs/finance-production-native/final.pt',6689024,'research baseline'),
 'finance-int8':('AURO Finance 6.7M · INT8','runs/quantized-v4/weights-8.pt',6689024,'storage gate passed'),
 'finance-int4':('AURO Finance 6.7M · INT4','runs/quantized-v4/weights-4.pt',6689024,'experimental compression'),
 'quality-6m':('AURO Language 6.7M · v4','runs/quality-language-v4/final.pt',6689024,'experimental language candidate'),
 'preference-6m':('AURO Conversation 6.7M · v5','runs/preference-language-v5/final.pt',6689024,'preference-alignment experiment'),
 'quality-int8':('AURO Language 6.7M · INT8','runs/quality-language-v4-quantized/weights-8.pt',6689024,'experimental language candidate'),
 'unified-6m':('AURO Unified 6.7M · v2','runs/unified-replay-v2/final.pt',6689024,'earlier experimental checkpoint'),
 'depth-9m':('AURO Depth12 9.84M · v3','runs/depth12-candidate-v3/final.pt',9836800,'earlier experimental checkpoint'),
 'growth-25m':('AURO CPU Growth 25.96M','runs/cpu-growth-25m-export/weights-8.pt',25960960,'brief CPU training; experimental'),
 'growth-512m-fp16':('AURO CPU Growth 512M · full checkpoint','runs/cpu-growth-512m/final.pt',512024064,'brief CPU training; experimental; high RAM'),
 'growth-512m':('AURO CPU Growth 512M','runs/cpu-growth-512m-export/weights-8.pt',512024064,'brief CPU training; experimental; high RAM'),
}
def entries(active):
 out=[]
 for key,(label,relative,params,stage) in CATALOG.items():
  p=ROOT/relative
  if p.exists() and p.with_suffix(p.suffix+'.sha256').exists() and (p.parent/'tokenizer.json').exists():
   out.append(dict(id=key,label=label,parameters=params or None,stage=stage,bytes=p.stat().st_size,loaded=active.resolve()==p.resolve()))
 return out
def resolve(key):
 if key not in CATALOG:raise ValueError('Unknown local model.')
 p=ROOT/CATALOG[key][1]
 if not p.is_file() or not p.with_suffix(p.suffix+'.sha256').is_file() or not (p.parent/'tokenizer.json').is_file():raise ValueError('Install the matching saved model package first.')
 return p
