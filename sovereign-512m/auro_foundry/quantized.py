"""Portable affine-free symmetric weight-only packing. Restore fp32 for reference runtime."""
import torch

def pack(state,bits):
 if bits not in (4,8):raise ValueError("bits must be 4 or 8")
 packed={};aliases={};seen={}
 for name,v in state.items():
  if not torch.isfinite(v).all():raise ValueError("nonfinite weights")
  key=(v.untyped_storage().data_ptr(),v.storage_offset(),tuple(v.shape),tuple(v.stride()),v.dtype)
  if key in seen:aliases[name]=seen[key];continue
  seen[key]=name
  x=v.detach().cpu().float().contiguous()
  if x.ndim!=2:
   packed[name]={'float':x};continue
  group=x.shape[1] if bits==8 else 64
  n=x.shape[1];pad=(-n)%group
  xx=torch.nn.functional.pad(x,(0,pad)).reshape(-1,group)
  limit=127 if bits==8 else 7
  scale=xx.abs().amax(dim=1).clamp_min(1e-12)/limit
  q=(xx/scale[:,None]).round().clamp(-limit,limit).to(torch.int8)
  if bits==4:
   codes=(q+8).to(torch.uint8)
   q=codes[:,0::2]|(codes[:,1::2]<<4)
  packed[name]={'codes':q,'scale':scale,'shape':list(x.shape),'group':group,'bits':bits}
 return {'tensors':packed,'aliases':aliases}

def restore(payload):
 state={}
 for k,e in payload['tensors'].items():
  if 'float' in e:state[k]=e['float'];continue
  q=e['codes']
  if e['bits']==4:
   q=torch.stack(((q&15).to(torch.int16)-8,(q>>4).to(torch.int16)-8),dim=-1).flatten(1)
  elif e['bits']!=8:raise ValueError('unsupported quantized format')
  x=(q.float()*e['scale'][:,None]).reshape(e['shape'][0],-1)[:,:e['shape'][1]].contiguous()
  state[k]=x
 for k,v in payload['aliases'].items():state[k]=state[v]
 return state

def restore_into(model,payload):
 """Decode one matrix at a time into existing parameter storage (bounded peak RAM)."""
 dest=model.state_dict();packed=payload['tensors'];aliases=payload['aliases']
 if set(dest)!=set(packed)|set(aliases) or set(packed)&set(aliases):raise ValueError('Quantized state keys mismatch.')
 with torch.no_grad():
  for name,e in packed.items():
   x=restore({'tensors':{name:e},'aliases':{}})[name]
   if x.shape!=dest[name].shape or not torch.isfinite(x).all():raise ValueError('Quantized tensor is invalid.')
   dest[name].copy_(x);del x
  for k,v in aliases.items():
   if v not in packed or dest[k].shape!=dest[v].shape:raise ValueError('Invalid quantized alias.')
   if dest[k].data_ptr()!=dest[v].data_ptr():dest[k].copy_(dest[v])
 return model
