"""Inference-only fused QKV and SwiGLU projections, optional BF16 storage."""
import torch
from torch import nn
from torch.nn import functional as F
from .model import GroupedQueryAttention, SwiGLU
class JoinedLinear(nn.Module):
    def __init__(self,modules):
        super().__init__();self.sizes=tuple(m.weight.size(0) for m in modules);self.weight=nn.Parameter(torch.cat([m.weight.detach() for m in modules]),requires_grad=False)
        if any(m.bias is not None for m in modules):self.bias=nn.Parameter(torch.cat([m.bias.detach() if m.bias is not None else m.weight.new_zeros(m.weight.size(0)) for m in modules]),requires_grad=False)
        else:self.register_parameter('bias',None)
    def forward(self,x):return F.linear(x,self.weight,self.bias).split(self.sizes,dim=-1)
class FusedAttention(GroupedQueryAttention):
    def __init__(self,src):
        nn.Module.__init__(self)
        for n in ('num_heads','num_kv_heads','head_dim','kv_repeats','dropout'):setattr(self,n,getattr(src,n))
        self.rope=src.rope;self.output=src.output;self.qkv=JoinedLinear([src.query,src.key,src.value])
    def _project(self,hidden,offset=0,*,positions=None):
        b,s,_=hidden.shape;q,k,v=self.qkv(hidden);q=q.reshape(b,s,self.num_heads,self.head_dim).transpose(1,2);k=k.reshape(b,s,self.num_kv_heads,self.head_dim).transpose(1,2);v=v.reshape(b,s,self.num_kv_heads,self.head_dim).transpose(1,2);q,k=self.rope(q,k,offset,positions=positions);return q,k,v
class FusedMLP(SwiGLU):
    def __init__(self,src):nn.Module.__init__(self);self.gate_up=JoinedLinear([src.gate,src.up]);self.down=src.down
    def forward(self,x):g,u=self.gate_up(x);return self.down(F.silu(g)*u)
@torch.no_grad()
def optimize_cpu(model,mode):
    if mode not in ('fused-fp32','fused-bf16') or model.training or next(model.parameters()).device.type!='cpu' or any(isinstance(x.attention,FusedAttention) for x in model.layers):raise ValueError('Requires fresh CPU eval model and supported fusion mode')
    if mode=='fused-bf16':
        ropes={id(layer.attention.rope):layer.attention.rope for layer in model.layers};phases=[(r,r.cos.clone(),r.sin.clone()) for r in ropes.values()];model.to(dtype=torch.bfloat16)
        for r,c,s in phases:r.cos=c;r.sin=s
    for layer in model.layers:layer.attention=FusedAttention(layer.attention);layer.mlp=FusedMLP(layer.mlp)
    return model.requires_grad_(False).eval()
