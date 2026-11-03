"""Exact original graph-neighbor diagnostic on the admitted GPU.

SHA words and all event fields retain v4 byte parity. Only sorted integer
membership search changes device; the diagnostic never filters an event.
"""
import numpy as np
from .p2_events_v4 import RootLaw as NativeLaw


class RootLaw(NativeLaw):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._gpu_keys=None

    def enable_gpu_neighbors(self,device):
        import torch
        if int(self.keys[-1])>=2**63:raise ValueError('Signed integer graph-key domain exceeded')
        self._gpu_keys=torch.from_numpy(np.array(self.keys,dtype=np.int64,copy=True)).to(device)
        self._neighbor_cache=None

    def source_neighbor(self,a,b):
        if self._gpu_keys is None:return super().source_neighbor(a,b)
        import torch
        key=(np.ascontiguousarray(a).tobytes(),np.ascontiguousarray(b).tobytes(),str(a.dtype),str(b.dtype),a.shape,b.shape)
        if self._neighbor_cache is not None and self._neighbor_cache[0]==key:return self._neighbor_cache[1].copy()
        with torch.no_grad():
            left=torch.from_numpy(np.array(a,dtype=np.int64,copy=True)).to(self._gpu_keys.device)
            right=torch.from_numpy(np.array(b,dtype=np.int64,copy=True)).to(self._gpu_keys.device)
            queries=torch.cat(((left<<32)|right,(right<<32)|left))
            position=torch.searchsorted(self._gpu_keys,queries,right=False)
            member=(position<len(self._gpu_keys))&(self._gpu_keys[position.clamp(max=len(self._gpu_keys)-1)]==queries)
            first,second=member.split(len(a));value=(first|second).cpu().numpy().copy()
        self._neighbor_cache=(key,value.copy())
        return value


def qualify_gpu_diagnostics(law,device):
    updates=(0,1,15,31,40959,81919,163839)
    reference=[law.events(u) for u in updates]
    law.enable_gpu_neighbors(device)
    for update,expected in zip(updates,reference):
        actual=law.events(update)
        if set(actual)!=set(expected):raise AssertionError('GPU diagnostic changed event fields')
        for key in actual:
            good=np.array_equal(actual[key],expected[key]) if isinstance(actual[key],np.ndarray) else actual[key]==expected[key]
            if not good:raise AssertionError('GPU integer membership changed event '+str(update)+'/'+key)
    return dict(status='passed',updates=list(updates),all_fields_bitwise=True,
        graph_keys=len(law.keys),scope='Exact integer source-neighbor diagnostic only; no events filtered or scientific math changed.')
