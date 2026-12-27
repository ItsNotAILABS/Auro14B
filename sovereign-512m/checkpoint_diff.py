"""Chunked exact hash and logical tensor diff. Excludes tied duplicate and optimizer."""
import argparse,json,math
from pathlib import Path
import torch
from auro_foundry.training import _sha256_file
def run(parent,child,expected_parent,expected_child):
 a,b=_sha256_file(parent),_sha256_file(child)
 if (a,b)!=(expected_parent,expected_child):raise ValueError('checkpoint identity mismatch')
 pa=torch.load(parent,weights_only=True,map_location='cpu',mmap=True);pb=torch.load(child,weights_only=True,map_location='cpu',mmap=True)
 x,y=pa['model'],pb['model'];assert set(x)==set(y)
 rows=[];total=changed=0;ss=base_ss=0.;maxd=0.
 for name in x:
  if name=='lm_head.weight':
   assert torch.equal(x[name],x['token_embedding.weight']) and torch.equal(y[name],y['token_embedding.weight']);continue
  u,v=x[name].reshape(-1),y[name].reshape(-1);assert u.shape==v.shape
  n=diff=0;ds=bs=0.;peak=0.
  for i in range(0,len(u),1048576):
   p=u[i:i+1048576].to(torch.float16).float();q=v[i:i+1048576].to(torch.float16).float();d=q-p
   n+=d.numel();diff+=int((d!=0).sum());ds+=float((d.double()**2).sum());bs+=float((p.double()**2).sum());peak=max(peak,float(d.abs().max()))
  total+=n;changed+=diff;ss+=ds;base_ss+=bs;maxd=max(maxd,peak)
  rows.append({'tensor':name,'parameters':n,'changed':diff,'fp16_value_rms_delta':math.sqrt(ds/n),'max_abs_delta':peak})
 return {'schema':'auro.checkpoint-diff.v1','parent_sha256':a,'child_sha256':b,'parent_step':pa['step'],'child_step':pb['step'],'parameters':total,'changed_parameters':changed,'changed_fraction':changed/total,'fp16_value_rms_delta':math.sqrt(ss/total),'relative_l2_delta':math.sqrt(ss/base_ss),'max_abs_delta':maxd,'tensors':rows,'limits':'Stored weights compared after both are rounded to FP16 to isolate changes at export precision; tied head counted once. Does not prove model performance, exact training causality or behavior.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--child',type=Path,required=True);p.add_argument('--parent-sha',required=True);p.add_argument('--child-sha',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);out=run(a.parent,a.child,a.parent_sha,a.child_sha);a.output.write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='tensors'},flush=True)
