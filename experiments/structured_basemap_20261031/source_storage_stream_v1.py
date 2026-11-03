"""UNADMITTED streamed counterpart to exact compact OpenAlex source storage.

Uses an owned snapshot of the guarded role mapping; no full-source duplicate or
neighbor lookup. Qualification and the full measured resource comparison
must precede production selection. Mapped pages count toward process memory.
"""
from __future__ import annotations

import hashlib
import json
import copy
import re
import time

import numpy as np
import torch


class CanonicalStreamedRows:
    """Owned immutable selectors and private reader/store wrappers.

    Ordinary mutation of the caller's Role, Source or store attribute aliases
    cannot change this mapping. Underlying source mappings must remain read
    only and open; foreign file/storage writes and deliberate mutation of
    private state are forbidden by the single-process integration contract.
    """
    def __init__(self,role,device,*,identity,canonical_sha256):
        if role.source.ds!='openalex' or role.name!='train_A_1000000' or role.shape!=(1000000,768):
            raise ValueError('Exact OpenAlex1M fitting role required')
        if not isinstance(canonical_sha256,str) or re.fullmatch('[0-9a-f]{64}',canonical_sha256) is None:
            raise ValueError('Exact canonical SHA256 required before source reads')
        if any(a.shape!=(1000000,) or a.dtype.kind not in 'iu' for a in (role.rows,role.ids)):
            raise ValueError('Exact ordered integer selector/ID vectors required')
        # Bytes-backed arrays cannot regain write permission through setflags.
        owned=copy.copy(role);owned.rows=np.frombuffer(role.rows.tobytes(),dtype=role.rows.dtype)
        owned.ids=np.frombuffer(role.ids.tobytes(),dtype=role.ids.dtype)
        owned.source=copy.copy(role.source);owned.source.store=copy.copy(role.source.store)
        store=owned.source.store
        if any(a.flags.writeable for a in store.arrays):raise ValueError('Read-only inherited source mappings required')
        store.arrays=tuple(array.view() for array in store.arrays)
        store.offsets=np.frombuffer(store.offsets.tobytes(),dtype=store.offsets.dtype)
        if hasattr(store,'available_source_rows') and store.available_source_rows.flags.writeable:
            raise ValueError('Read-only inherited physical index required')
        if hasattr(store,'available_source_rows'):store.available_source_rows=store.available_source_rows.view()
        self._role=owned;self.device=torch.device(device);self.dtype=torch.float32;self.shape=owned.shape
        self._identity_json=json.dumps(identity,sort_keys=True,allow_nan=False)
        self._canonical_sha256=canonical_sha256

    def __len__(self):return self.shape[0]

    @property
    def identity(self):return json.loads(self._identity_json)

    @property
    def canonical_sha256(self):return self._canonical_sha256

    def __getitem__(self,key):
        if isinstance(key,torch.Tensor):
            if key.ndim!=1 or key.dtype not in (torch.int32,torch.int64):raise IndexError('Complete rows with1D integer IDs required')
            if not 1<=key.numel()<=18432:raise IndexError('Gather must contain1..18432 rows before device transfer')
            rows=key.detach().cpu().numpy().astype(np.int64,copy=False)
        elif isinstance(key,np.ndarray):
            if key.ndim!=1 or key.dtype.kind not in 'iu':raise IndexError('Complete rows with1D integer IDs required')
            if not 1<=key.size<=18432:raise IndexError('Gather must contain1..18432 rows before ID conversion')
            if key.size and (np.any(key<0) or np.any(key>=len(self))):raise IndexError('Rows outside the exact role')
            rows=key.astype(np.int64,copy=False)
        elif isinstance(key,slice):
            if key.step is not None and (isinstance(key.step,(bool,np.bool_)) or not isinstance(key.step,(int,np.integer)) or key.step!=1):
                raise IndexError('Only integer unit-stride complete-row slices permitted')
            begin=0 if key.start is None else key.start;end=len(self) if key.stop is None else key.stop
            if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) for v in (begin,end)) or not 0<=begin<=end<=len(self):
                raise IndexError('Invalid exact row slice')
            if not 1<=end-begin<=18432:raise IndexError('Gather must contain1..18432 rows before allocating IDs')
            rows=np.arange(begin,end,dtype=np.int64)
        else:raise IndexError('Partial-coordinate/scalar/Boolean indexing is not a registered gather')
        if not 1<=len(rows)<=18432 or np.any(rows<0) or np.any(rows>=len(self)):
            raise IndexError('Only bounded1..18432-row source gathers are registered')
        values=np.ascontiguousarray(self._role[rows])
        if values.shape!=(len(rows),768) or values.dtype!=np.float32 or not np.isfinite(values).all():
            raise ValueError('Guarded canonical source boundary changed')
        return torch.as_tensor(values,device=self.device)


def prepare(role,device,*,identity,expected_canonical_sha256):
    started=time.monotonic();digest=hashlib.sha256()
    # Validate first, then scan the same owned immutable mapping that gathers
    # will use. The unverified view never escapes on a failed digest.
    view=CanonicalStreamedRows(role,device,identity=identity,canonical_sha256=expected_canonical_sha256)
    for begin in range(0,len(view),4096):
        end=min(begin+4096,len(view));values=np.ascontiguousarray(view._role[begin:end])
        if values.shape!=(end-begin,768) or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('Invalid guarded canonical source')
        digest.update(memoryview(values).cast('B'))
    if digest.hexdigest()!=expected_canonical_sha256:raise ValueError('Whole streamed role differs from inherited graph input')
    return view,dict(schema='canonical-streamed-source-qualification-v1',identity=view.identity,rows=len(view),
        canonical_sha256=digest.hexdigest(),exact_whole_role=True,wall_seconds=time.monotonic()-started,
        owned_selector_id_bytes=view._role.rows.nbytes+view._role.ids.nbytes,
        policy='Original guarded FP32 canonical read through owned immutable ordered selectors/IDs and private Source/store wrappers; up to18432 complete rows, no new quantization/full-source copy. Existing read-only source mappings remain shared and must stay open/unchanged.',
        memory_scope='No claimed zero memory: mapped pages, read staging, ID transfers, host/device gathered rows, allocator reserve and model/event state count toward complete measured peaks.',
        scope='Whole-role input identity only; paired gather/event/model/serving parity and complete cost remain separate qualifications.')
