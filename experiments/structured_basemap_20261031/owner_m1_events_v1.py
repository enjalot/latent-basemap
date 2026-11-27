"""M1's registered FP64 FIFO alias and counter-based weighted event law."""
import hashlib
import math
import numpy as np
from numba import njit


def stage_key(role_sha256,stage):
    value=stage.encode()
    payload=b'M1-curved-atlas-screen-v2\0'+bytes.fromhex(role_sha256)+len(value).to_bytes(4,'little')+value+(42).to_bytes(8,'little')
    raw=hashlib.sha256(payload).digest()[:8]
    return int.from_bytes(raw[:4],'little'),int.from_bytes(raw[4:],'little')


@njit(cache=False,fastmath=False,parallel=False)
def philox(update,slot,role,channel,attempt,k0,k1):
    mask=np.uint64(0xffffffff);c0=np.uint64(update);c1=np.uint64(slot+role*(1<<31));c2=np.uint64(0);c3=np.uint64(channel*(1<<20)+attempt)
    akey=np.uint64(k0);bkey=np.uint64(k1)
    for _ in range(10):
        a=c0*np.uint64(0xD2511F53);b=c2*np.uint64(0xCD9E8D57)
        c0,c1,c2,c3=((b>>np.uint64(32))^c1^akey)&mask,b&mask,((a>>np.uint64(32))^c3^bkey)&mask,a&mask
        akey=(akey+np.uint64(0x9E3779B9))&mask;bkey=(bkey+np.uint64(0xBB67AE85))&mask
    return c0,c1,c2,c3


@njit(cache=False,fastmath=False,parallel=False)
def integer53(update,slot,role,channel,bound,k0,k1):
    limit=((1<<53)//bound)*bound
    for attempt in range(1<<20):
        word=philox(update,slot,role,channel,attempt,k0,k1)
        bits=((word[0]>>np.uint64(5))<<np.uint64(26))|(word[1]>>np.uint64(6))
        if bits<np.uint64(limit):return np.int64(bits%np.uint64(bound)),attempt+1
    raise ValueError('Registered M1 unbiased integer rejection guard exhausted')


@njit(cache=False,fastmath=False,parallel=False)
def uniform53(update,slot,role,channel,k0,k1):
    word=philox(update,slot,role,channel,0,k0,k1)
    bits=((word[0]>>np.uint64(5))<<np.uint64(26))|(word[1]>>np.uint64(6))
    return np.float64(bits)/(1<<53)


@njit(cache=False,fastmath=False,parallel=False)
def alias_fifo(weights,total):
    n=len(weights);scaled=np.empty(n,np.float64);threshold=np.ones(n,np.float64);alias=np.arange(n,dtype=np.int32)
    small=np.empty(2*n,np.int32);large=np.empty(2*n,np.int32);ss=se=ls=le=0
    for i in range(n):
        scaled[i]=(n*np.float64(weights[i]))/total
        if scaled[i]<1:small[se]=i;se+=1
        else:large[le]=i;le+=1
    while ss<se and ls<le:
        i=small[ss];j=large[ls];ss+=1;ls+=1
        if not np.isfinite(scaled[i]) or not 0<=scaled[i]<=1:raise ValueError('Invalid unclamped M1 alias threshold')
        threshold[i]=scaled[i];alias[i]=j;scaled[j]=(scaled[j]+scaled[i])-1
        if not np.isfinite(scaled[j]) or scaled[j]<0:raise ValueError('Invalid unclamped M1 alias remainder')
        if scaled[j]<1:small[se]=j;se+=1
        else:large[le]=j;le+=1
    return threshold,alias


def alias_table(weights):
    weights=np.asarray(weights)
    if weights.ndim!=1 or not len(weights) or not np.isfinite(weights).all() or np.any(weights<=0):
        raise ValueError('Original finite strictly positive graph weights required')
    total=math.fsum(float(w) for w in weights)
    threshold,alias=alias_fifo(weights,total)
    counts=np.ceil(threshold*(1<<53)).astype(np.uint64)
    probability=counts.astype(np.float64)/(1<<53)
    finite=(probability+np.bincount(alias,weights=1-probability,minlength=len(weights)))/len(weights)
    target=weights.astype(np.float64)/total
    if np.any(finite<=0):raise ValueError('An original edge became unaddressable')
    audit=dict(total_weight_fsum=total,records=len(weights),all_records_addressable=True,
        finite_mass_sum=math.fsum(float(v) for v in finite),max_absolute_error=float(np.max(np.abs(finite-target))),
        L1_absolute_error=math.fsum(float(v) for v in np.abs(finite-target)),
        law='FIFO FP64 Vose in original directed ordinal order; exact-uniform column plus independent53bit threshold uniform; acceptance iff U<q.')
    return threshold,alias,counts,audit


@njit(cache=False,fastmath=False,parallel=False)
def global_pack(update,left_edges,right_edges,threshold,alias,k0,k1,rows=1000000):
    left=np.empty(16384,np.int64);right=np.empty(16384,np.int64);edges=np.empty(1638,np.int64);attempts=0
    for slot in range(1638):
        col,used=integer53(update,slot,0,0,len(threshold),k0,k1);attempts+=used
        edge=col if uniform53(update,slot,0,1,k0,k1)<threshold[col] else alias[col]
        edges[slot]=edge;left[slot]=left_edges[edge];right[slot]=right_edges[edge]
    for slot in range(14746):
        a,used=integer53(update,slot,1,0,rows,k0,k1);attempts+=used
        b,used=integer53(update,slot,1,1,rows-1,k0,k1);attempts+=used
        left[1638+slot]=a;right[1638+slot]=b+(b>=a)
    return left,right,edges,attempts


def pack_digest(update,left,right,ids,key,stage='global'):
    target=np.r_[np.ones(1638,np.uint8),np.zeros(14746,np.uint8)]
    h=hashlib.sha256(b'M1-accepted-event-pack-v1\0')
    h.update(int(key[0]).to_bytes(4,'little')+int(key[1]).to_bytes(4,'little'));h.update(int(update).to_bytes(8,'little'))
    for value in (np.asarray(ids[left],dtype='<u8'),np.asarray(ids[right],dtype='<u8'),target,
                  np.full(16384,-1,dtype='<i4'),np.ones(16384,dtype='<f8')):h.update(value.tobytes())
    return h.hexdigest()
