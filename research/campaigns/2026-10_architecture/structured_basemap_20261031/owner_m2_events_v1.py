"""Registered M2 Philox4x32-10 accepted-event law, single CPU core."""
import numpy as np
from numba import njit


@njit(cache=False,fastmath=False,parallel=False)
def words(update,slot,purpose,retry):
    mask=np.uint64(0xffffffff);c0=np.uint64(update);c1=np.uint64(slot);c2=np.uint64(purpose);c3=np.uint64(retry);k0=np.uint64(42);k1=np.uint64(0)
    for _ in range(10):
        a=c0*np.uint64(0xD2511F53);b=c2*np.uint64(0xCD9E8D57)
        c0,c1,c2,c3=((b>>np.uint64(32))^c1^k0)&mask,b&mask,((a>>np.uint64(32))^c3^k1)&mask,a&mask
        k0=(k0+np.uint64(0x9E3779B9))&mask;k1=(k1+np.uint64(0xBB67AE85))&mask
    return c0,c1,c2,c3


@njit(cache=False,fastmath=False,parallel=False)
def word64(update,slot,purpose,retry):
    w=words(update,slot,purpose,retry);return (w[0]<<np.uint64(32))|w[1]


@njit(cache=False,fastmath=False,parallel=False)
def event(update,original_a,original_b,edge_indices,cdf,paths,postings,offsets,inverse):
    left=np.empty(10240,np.int64);right=np.empty(10240,np.int64);prefix=np.empty(10240,np.int64);edges=np.empty(1024,np.int64);attempts=0
    total=cdf[-1]
    for slot in range(1024):
        u=np.float64(word64(update,slot,0,0)>>np.uint64(11))/(1<<53);value=u*total
        if value>=total:value=np.nextafter(total,0.)
        edge=edge_indices[np.searchsorted(cdf,value,side='right')];edges[slot]=edge
        a=original_a[edge];b=original_b[edge]
        if words(update,slot,1,0)[0]&np.uint64(1):a,b=b,a
        p=paths[a];left[slot]=a;right[slot]=b;prefix[slot]=p
        bound=np.uint64(offsets[p+1]-offsets[p]-1)
        if bound<1:raise ValueError('Empty nonself M2 prefix pool')
        maximum=np.uint64(0xffffffffffffffff);remainder=((maximum%bound)+np.uint64(1))%bound
        limit=maximum-remainder+np.uint64(1) if remainder else np.uint64(0)
        for negative in range(9):
            accepted=False;word=np.uint64(0)
            for retry in range(10000):
                attempts+=1;word=word64(update,slot,2+negative,retry)
                if remainder==0 or word<limit:accepted=True;break
            if not accepted:raise ValueError('Registered Philox rejection guard exhausted')
            local=np.int64(word%bound);anchor_position=inverse[a]
            if local>=anchor_position:local+=1
            j=1024+slot*9+negative;left[j]=a;right[j]=postings[offsets[p]+local];prefix[j]=p
    return left,right,prefix,edges,attempts


def tables(paths):
    postings=np.argsort(paths,kind='stable').astype(np.int64)
    counts=np.bincount(paths,minlength=4369);offsets=np.r_[0,np.cumsum(counts)].astype(np.int64)
    inverse=np.empty(len(paths),np.int64)
    inverse[postings]=np.arange(len(paths))-np.repeat(offsets[:-1],counts)
    return postings,offsets,inverse
