"""UNADMITTED exact Philox4x32-10 integer primitives and the P3 event law.

The frozen P3 scalar fixture is normative. Agreement with it, known-answer
vectors, rejection boundaries and both numerical backends must qualify before
use. This module performs no random generation until explicitly called.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch

MASK=(1<<32)-1


def mulhi_lo(word,constant):
    """32x32 multiplication with16-bit limbs; no signed64 overflow."""
    low_word=word&65535;high_word=word>>16
    low=low_word*(constant&65535)
    middle=high_word*(constant&65535)+low_word*(constant>>16)+(low>>16)
    result_low=(low&65535)|((middle&65535)<<16)
    result_high=high_word*(constant>>16)+(middle>>16)
    return result_high,result_low


def philox4x32(counter,key):
    if counter.dtype!=torch.int64 or counter.shape[-1]!=4 or bool(((counter<0)|(counter>MASK)).any()):
        raise ValueError('Four unsigned32 counter words in an int64 tensor required')
    if not isinstance(key,tuple) or len(key)!=2 or any(type(k) is not int or not 0<=k<=MASK for k in key):
        raise ValueError('Two exact unsigned32 key words required')
    c0,c1,c2,c3=counter.unbind(dim=-1);k0,k1=key
    for _ in range(10):
        ahi,alo=mulhi_lo(c0,0xD2511F53);bhi,blo=mulhi_lo(c2,0xCD9E8D57)
        c0,c1,c2,c3=bhi^c1^k0,blo,ahi^c3^k1,alo
        k0=(k0+0x9E3779B9)&MASK;k1=(k1+0xBB67AE85)&MASK
    return torch.stack((c0,c1,c2,c3),dim=-1)


def rejection_accepts(word,bound):
    """Strict inequality: equality with the boundary is rejected."""
    limit=(1<<32)-((1<<32)%bound)
    return word<limit


def uniform_index(bound,base_counter,key,*,retry_axis=3,max_attempts=10000):
    if type(bound) is not int or not 0<bound<=1<<32:raise ValueError('Scalar bound must be in1..2**32')
    if type(retry_axis) is not int or not 0<=retry_axis<4:raise ValueError('Invalid rejection-counter axis')
    if type(max_attempts) is not int or not 0<max_attempts<=10000:raise ValueError('Finite registered rejection guard required')
    if base_counter.ndim!=2 or base_counter.shape[1]!=4 or base_counter.dtype!=torch.int64:
        raise ValueError('One four-word counter per requested event required')
    if bool((base_counter[:,retry_axis]!=0).any()):raise ValueError('A fresh draw starts at rejection counter zero')
    result=torch.empty(len(base_counter),dtype=torch.int64,device=base_counter.device)
    attempts=torch.zeros_like(result);pending=torch.arange(len(result),device=result.device)
    for retry in range(max_attempts):
        if not len(pending):return result,attempts
        counters=base_counter[pending].clone();counters[:,retry_axis]=retry
        word=philox4x32(counters,key)[:,0]
        accepted=rejection_accepts(word,bound)
        chosen=pending[accepted];result[chosen]=word[accepted]%bound;attempts[pending]+=1
        pending=pending[~accepted]
    if len(pending):raise RuntimeError('Philox rejection guard exhausted; fail without replacing events')
    return result,attempts


def uniform53(counter,key):
    """Prospective M1 draw: high27 then high26 bits of words0/1, in[0,1)."""
    words=philox4x32(counter,key)
    bits=(words[...,0]>>5)*(1<<26)+(words[...,1]>>6)
    return bits.to(torch.float64)/(1<<53)


def p3_counters(update,count,stream,device):
    if type(update) is not int or not 0<=update<=MASK or type(count) is not int or not 0<count<=MASK:
        raise ValueError('Invalid P3 successful-update or event counter')
    if stream not in (0,1,2,3):raise ValueError('Unregistered P3 stream')
    result=torch.zeros((count,4),dtype=torch.int64,device=device)
    result[:,0]=update;result[:,1]=torch.arange(count,device=device);result[:,2]=stream
    return result


@dataclass
class P3Pack:
    left:torch.Tensor
    right:torch.Tensor
    targets:torch.Tensor
    positive_edge_rows:torch.Tensor
    negative_anchor_sides:torch.Tensor
    attempts:dict

    def digest(self,ordered_ids):
        """Witness actual immutable IDs, targets and retained multiplicities."""
        digest=hashlib.sha256(b'P3-ordered-event-pack-v1\0')
        for name,value in [('left_ids',ordered_ids[self.left]),('right_ids',ordered_ids[self.right]),
                           ('targets',self.targets),('positive_edge_rows',self.positive_edge_rows),
                           ('negative_anchor_sides',self.negative_anchor_sides)]:
            value=value.detach().cpu().contiguous()
            digest.update(name.encode()+b'\0'+str(value.dtype).encode()+b'\0'+str(tuple(value.shape)).encode()+b'\0')
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()


class P3Events:
    """Stateless event counter; the transactional runner alone commits it.

    Source rows retain the exact inherited artifact order and soft weights.
    No self/family/graph-neighbor filtering is added to positive edge records.
    Negative partners exclude only their sampled identical row.
    """
    def __init__(self,left,right,weight,*,rows,dataset_id,identity):
        if type(rows) is not int or not 2<=rows<=1<<32 or type(dataset_id) is not int or dataset_id not in (0,1):raise ValueError('Invalid P3 population/key')
        if left.ndim!=1 or not len(left) or left.shape!=right.shape or weight.shape!=left.shape or len(left)>1<<32:
            raise ValueError('Exact nonempty inherited edge records required')
        if left.dtype!=torch.int64 or right.dtype!=torch.int64 or weight.dtype!=torch.float32:
            raise ValueError('Frozen int64 rows/FP32 soft weights required')
        if left.device!=right.device or left.device!=weight.device:raise ValueError('Graph arrays must share the measured device')
        if bool(((left<0)|(left>=rows)|(right<0)|(right>=rows)).any()):raise ValueError('Edge endpoint outside the declared support')
        if not bool(torch.isfinite(weight).all()) or not bool(((weight>=0)&(weight<=1)).all()):raise ValueError('Invalid original fuzzy soft targets')
        self._left=left;self._right=right;self._weight=weight
        self._versions=(left._version,right._version,weight._version)
        self._rows=rows;self._key=(271030,dataset_id)
        self._identity_json=json.dumps(identity,sort_keys=True,allow_nan=False)

    @property
    def identity(self):return json.loads(self._identity_json)

    @property
    def rows(self):return self._rows

    @property
    def key(self):return self._key

    def _check_versions(self):
        if (self._left._version,self._right._version,self._weight._version)!=self._versions:
            raise RuntimeError('Bound source edge records changed after event-stream construction')

    def events(self,successful_update):
        self._check_versions()
        device=self._left.device
        edges,positive_attempts=uniform_index(len(self._left),p3_counters(successful_update,1638,0,device),self.key)
        side,anchor_attempts=uniform_index(2,p3_counters(successful_update,14746,1,device),self.key)
        partner,partner_attempts=uniform_index(self.rows-1,p3_counters(successful_update,14746,2,device),self.key)
        positive_left=self._left[edges];positive_right=self._right[edges]
        reused=torch.arange(14746,device=device)%1638
        negative_left=torch.where(side==0,positive_left[reused],positive_right[reused])
        negative_right=partner+(partner>=negative_left).to(torch.int64)
        result=P3Pack(torch.cat((positive_left,negative_left)),torch.cat((positive_right,negative_right)),
                      torch.cat((self._weight[edges],torch.zeros(14746,device=device,dtype=torch.float32))),edges,side,
                      dict(positive_edge=positive_attempts,negative_side=anchor_attempts,negative_partner=partner_attempts))
        self._check_versions()
        return result
