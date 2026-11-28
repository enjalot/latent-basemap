"""UNADMITTED compact storage of the existing canonical source representation.

The guarded reader already emits FP16 source/PCA rows followed by an FP32 row
norm. This adapter retains those existing FP16 bytes plus the exact CPU FP32
divisor, then reconstructs selected FP32 rows on device. It is admissible only
after whole-role bitwise equality to the original reader has been measured.
It introduces no new quantization, embedding or source relationship.
"""
from __future__ import annotations

import hashlib
import json
import re
import time

import numpy as np
import torch


class CanonicalHalfRows:
    """Full-row FP32 gathers from private, version-guarded FP16 backing.

    Ordinary in-place mutations through an externally retained constructor
    alias invalidate the view. Callers must not use ``.data`` or raw storage
    mutation to bypass Torch's version counter. This is a single-process
    integration contract, not a security boundary against arbitrary Python.
    Identity authentication remains the registered wrapper's responsibility.
    """
    def __init__(self,raw,divisor,*,identity,canonical_sha256):
        if raw.ndim!=2 or raw.shape[1]!=768 or raw.dtype!=torch.float16:
            raise ValueError('Existing FP16 canonical source rows required')
        if divisor.shape!=(len(raw),1) or divisor.dtype!=torch.float32 or divisor.device!=raw.device:
            raise ValueError('Exact FP32 divisor must align with the resident source')
        if not bool(torch.isfinite(divisor).all()) or not bool((divisor>0).all()):
            raise ValueError('Invalid canonical row divisors')
        if not isinstance(canonical_sha256,str) or re.fullmatch('[0-9a-f]{64}',canonical_sha256) is None:
            raise ValueError('Exact canonical SHA256 required')
        if not raw.is_contiguous() or not divisor.is_contiguous():
            raise ValueError('Contiguous source backing required')
        self._raw=raw;self._divisor=divisor
        try:self._versions=(raw._version,divisor._version)
        except RuntimeError as exc:raise ValueError('Versioned backing is required; inference tensors are unsupported') from exc
        self._identity_json=json.dumps(identity,sort_keys=True,allow_nan=False)
        self._canonical_sha256=canonical_sha256
        self.shape=raw.shape;self.dtype=torch.float32;self.device=raw.device

    @property
    def identity(self):return json.loads(self._identity_json)

    @property
    def canonical_sha256(self):return self._canonical_sha256

    def __len__(self):return len(self._raw)

    def _check_versions(self):
        if (self._raw._version,self._divisor._version)!=self._versions:
            raise RuntimeError('Canonical source backing changed after verification')

    def _row_key(self,key):
        # Only complete rows may be requested. Negative/Boolean/tuple keys,
        # multidimensional selectors and partial-feature keys are forbidden.
        if isinstance(key,slice):
            if key.step is not None and (isinstance(key.step,(bool,np.bool_)) or not isinstance(key.step,(int,np.integer)) or key.step!=1):
                raise IndexError('Only unit-stride row slices are supported')
            start=0 if key.start is None else key.start;stop=len(self) if key.stop is None else key.stop
            if any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) for v in (start,stop)):
                raise IndexError('Integer row slice bounds required')
            if not 0<=start<=stop<=len(self):raise IndexError('Row slice outside the frozen role')
            return slice(int(start),int(stop),1)
        if isinstance(key,(int,np.integer)) and not isinstance(key,(bool,np.bool_)):
            if not 0<=int(key)<len(self):raise IndexError('Row outside the frozen role')
            return int(key)
        if isinstance(key,np.ndarray):
            if key.ndim!=1 or key.dtype.kind not in 'iu':raise IndexError('One-dimensional integer row IDs required')
            if key.size and (np.any(key<0) or np.any(key>=len(self))):raise IndexError('Row outside the frozen role')
            return torch.as_tensor(key.astype(np.int64,copy=False),device=self.device)
        if isinstance(key,torch.Tensor):
            if key.ndim!=1 or key.dtype not in (torch.int32,torch.int64):raise IndexError('One-dimensional integer row IDs required')
            if key.numel() and bool(((key<0)|(key>=len(self))).any()):raise IndexError('Row outside the frozen role')
            return key.to(device=self.device,dtype=torch.int64)
        raise IndexError('Only full rows with integer IDs or a row slice may be selected')

    def __getitem__(self,key):
        self._check_versions();key=self._row_key(key)
        out=self._raw[key].float()/self._divisor[key]
        self._check_versions()
        return out

    def resident_bytes(self):
        # A view can retain a larger allocation than its logical shape.
        self._check_versions()
        return self._raw.untyped_storage().nbytes()+self._divisor.untyped_storage().nbytes()


@torch.inference_mode(False)
def materialize_exact(role,device,*,identity,expected_canonical_sha256,chunk_rows=4096):
    """Whole-source input equivalence is checked before this view is returned.

    The caller has already verified the source role and its inherited graph
    producer's exact normalized-input digest. A failure is retained/charged as
    a failed representation path, not repaired by loosening equality.
    """
    if type(chunk_rows) is not int or chunk_rows not in (4096,20000):raise ValueError('Register either the 4096-row or original MONET 20000-row read shape')
    if role.shape[1]!=768 or len(role)==0:raise ValueError('Nonempty guarded source role required')
    if not isinstance(expected_canonical_sha256,str) or re.fullmatch('[0-9a-f]{64}',expected_canonical_sha256) is None:
        raise ValueError('Exact inherited normalized-input identity required')
    identity=json.loads(json.dumps(identity,sort_keys=True,allow_nan=False))
    device=torch.device(device);started=time.monotonic()
    raw_device=torch.empty((len(role),768),dtype=torch.float16,device=device)
    divisors_device=torch.empty((len(role),1),dtype=torch.float32,device=device)
    host_digest=hashlib.sha256();device_digest=hashlib.sha256();raw_digest=hashlib.sha256();divisor_digest=hashlib.sha256()
    for begin in range(0,len(role),chunk_rows):
        end=min(begin+chunk_rows,len(role));rows=role.rows[begin:end]
        raw=role.source.raw_rows(rows)
        if raw.shape!=(end-begin,768) or raw.dtype!=np.float16:raise ValueError('Reader source representation changed')
        raw=np.ascontiguousarray(raw);fp32=raw.astype(np.float32)
        norms=np.linalg.norm(fp32,axis=1,keepdims=True)
        if not np.isfinite(norms).all() or not np.all(norms>0):raise ValueError('Original canonical reader requires finite positive row norms')
        divisor=norms
        canonical=np.ascontiguousarray(fp32/divisor)
        if not np.isfinite(canonical).all():raise FloatingPointError('Nonfinite original canonical source')
        raw_device[begin:end].copy_(torch.from_numpy(raw).to(device))
        divisors_device[begin:end].copy_(torch.from_numpy(divisor).to(device))
        reconstructed=(raw_device[begin:end].float()/divisors_device[begin:end]).cpu().numpy()
        if not np.array_equal(reconstructed,canonical):
            raise ValueError('Device reconstruction differs from canonical input; compact source path is unqualified')
        host_digest.update(memoryview(canonical).cast('B'));device_digest.update(memoryview(np.ascontiguousarray(reconstructed)).cast('B'))
        raw_digest.update(memoryview(raw).cast('B'));divisor_digest.update(memoryview(divisor).cast('B'))
    if host_digest.hexdigest()!=expected_canonical_sha256 or device_digest.hexdigest()!=expected_canonical_sha256:
        raise ValueError('Whole-role source bytes differ from the inherited graph input')
    view=CanonicalHalfRows(raw_device,divisors_device,identity=identity,canonical_sha256=host_digest.hexdigest())
    return view,dict(schema='canonical-source-storage-qualification-v1',identity=identity,rows=len(role),
        canonical_sha256=host_digest.hexdigest(),reconstructed_sha256=device_digest.hexdigest(),
        existing_fp16_sha256=raw_digest.hexdigest(),divisor_sha256=divisor_digest.hexdigest(),
        exact_whole_role=True,resident_bytes=view.resident_bytes(),canonical_uncompressed_bytes=len(role)*768*4,
        divisor_policy='Original CPU FP32 linalg norm; finite strictly positive norm required with no floor or added epsilon.',
        wall_seconds=time.monotonic()-started,chunk_rows=chunk_rows,
        scope='Placement value bytes only. Ordered IDs/families, role/graph/environment authentication, sampler/model/export/scorer correctness and full working-set cost remain separate.',
        memory_scope='Backing storage only; source reader, construction chunks, gather outputs, allocator reserve, mapped pages and all other stage memory require measured total peaks.',
        storage_change='Prospective R4 storage substitution for streamed source rows; not automatically admitted by byte equality.')
