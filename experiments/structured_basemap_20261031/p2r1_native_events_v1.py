"""Same P2 events with compiled SHA words and exact repeated-query reuse.

This preserves every original event/diagnostic field. The one-entry neighbor
cache compares complete input bytes; it never substitutes a hash comparison
or changes the immutable original graph. Returned arrays are independent.
"""
import ctypes
import hashlib
import struct
from types import MappingProxyType
import numpy as np
from . import p2r1_events_v1 as original
from .p2r1_events_v1 import RootLaw as FiniteLaw


class RootLaw(FiniteLaw):
    def __init__(self,*args,native_library,**kwargs):
        super().__init__(*args,**kwargs)
        self._native=ctypes.CDLL(str(native_library))
        pointer=ctypes.c_void_p
        self._native.p2_events.argtypes=[ctypes.c_uint64,ctypes.c_uint64,pointer,pointer,pointer,
            ctypes.c_uint64,pointer,pointer,pointer,pointer]
        self._native.p2_events.restype=ctypes.c_int
        self._neighbor_cache=None

    def source_neighbor(self,a,b):
        key=(np.ascontiguousarray(a).tobytes(),np.ascontiguousarray(b).tobytes(),str(a.dtype),str(b.dtype),a.shape,b.shape)
        if self._neighbor_cache is not None and self._neighbor_cache[0]==key:
            return self._neighbor_cache[1].copy()
        value=super().source_neighbor(a,b)
        self._neighbor_cache=(key,value.copy())
        return value

    def events(self,successful_update):
        update=original.integer(successful_update,'successful_update')
        a=np.empty(original.EVENTS,np.uint32);b=np.empty(original.EVENTS,np.uint32)
        edge=np.empty(original.EVENTS,np.int64);attempts=ctypes.c_uint64()
        status=self._native.p2_events(len(self.ids),len(self.a),self.cdf.ctypes.data,self.a.ctypes.data,self.b.ctypes.data,
            update,a.ctypes.data,b.ctypes.data,edge.ctypes.data,ctypes.byref(attempts))
        if status:raise RuntimeError('Native original P2 counter failed '+str(status))
        labels=np.zeros(original.EVENTS,np.float32);labels[:original.POSITIVE]=1
        effective=np.ones(original.EVENTS,np.float32);charts=np.full(original.EVENTS,-1,np.int32)
        ids_a=self.ids[a].copy();ids_b=self.ids[b].copy()
        payload=(original.PROTOCOL+b'ordered-root-pack-v1\0'+struct.pack('<QQ',original.ROOT_SEED,update)
            +np.asarray(ids_a,dtype='<u8').tobytes()+np.asarray(ids_b,dtype='<u8').tobytes()
            +np.asarray(labels,dtype='<f4').tobytes()+np.asarray(effective,dtype='<f4').tobytes()
            +np.asarray(charts,dtype='<i4').tobytes())
        pack=dict(update=update,a=a,b=b,ids_a=ids_a,ids_b=ids_b,label=labels,effective_weight=effective,
            requested_chart=charts,original_edge_index=edge,event_sha256=hashlib.sha256(payload).hexdigest(),
            uniform_word_attempts=int(attempts.value),negative_source_neighbor_count=int(self.source_neighbor(a[original.POSITIVE:],b[original.POSITIVE:]).sum()))
        for key,value in list(pack.items()):
            if isinstance(value,np.ndarray):pack[key]=original.owned(value,value.dtype,1,key)
        return MappingProxyType(pack)
