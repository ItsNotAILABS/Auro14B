"""CPU vectorized batch gather over the native packed token stream."""
from pathlib import Path
import numpy as np
import torch
class PackedBatchLoader:
    """Preserve sampler order and drop_last semantics without per-item copies/collation.

    Intended for bounded CPU memmap, no workers or pinning; distributed sampler
    still owns epoch/order. Do not use as a drop-in for arbitrary datasets.
    """
    def __init__(self,dataset,batch_size,sampler=None,drop_last=False):
        if batch_size<1:raise ValueError("batch_size must be positive")
        self.dataset=dataset;self.batch_size=int(batch_size)
        self.sampler=sampler if sampler is not None else range(len(dataset))
        self.drop_last=bool(drop_last)
        self.offsets=np.arange(dataset.sequence_length+1,dtype=np.int64)
    def __len__(self):
        n=len(self.sampler)
        return n//self.batch_size if self.drop_last else (n+self.batch_size-1)//self.batch_size
    def gather(self,indices):
        # Advanced indexing returns an owned array; cast once to a Torch long
        # backing buffer. Preserve independent x/y writes like default collate.
        ds=self.dataset
        ix=np.asarray(indices,dtype=np.int64)
        ix=np.where(ix<0,ix+len(ds),ix)
        if np.any((ix<0)|(ix>=len(ds))):raise IndexError("batch index out of range")
        starts=np.minimum(ix*ds.stride,len(ds.tokens)-ds.sequence_length-1)
        tokens=np.asarray(ds.tokens[starts[:,None]+self.offsets[None,:]],dtype=np.int64)
        x=torch.from_numpy(np.ascontiguousarray(tokens[:,:-1]))
        y=torch.from_numpy(np.ascontiguousarray(tokens[:,1:]))
        return x,y
    def __iter__(self):
        batch=[]
        for index in self.sampler:
            batch.append(index)
            if len(batch)==self.batch_size:
                yield self.gather(batch);batch=[]
        if batch and not self.drop_last:yield self.gather(batch)
