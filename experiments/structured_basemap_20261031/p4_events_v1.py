"""UNADMITTED prospective P4 uniform-anchor/binary-event stream.

This is not the P1 weighted-neighbor/complement law or P3 soft-edge law.
Only an admitted caller can supply the exact inherited A1M CSR. Positive
CSR rows contain all original legal nonself directed neighbors, including
same-family neighbors; no family filtering or weight resampling is added.
Production preparation must prove that policy against the inherited bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import torch

from .philox_events_v1 import philox4x32, MASK


POLICY=dict(seed=20261030,stage_ids={'warm':0,'residual':1},positive_events=1638,
    negative_events=14746,positive='Cycle a CPU torch.randperm of all positive-degree anchors, then uniform original nonself outgoing neighbor.',
    permutation='Independent CPU torch.Generator seed20261030+stage_id; next permutation only after the full preceding cycle; generator/permutation/cursor serialized.',
    draws='Philox4x32-10 key(seed,stage_id); counter(successful_update,event_index,draw_kind,rejection_index); word0; strict unbiased rejection; draw_kind0=positive neighbor,1=negative partner.',
    negatives='Cyclic reuse of positive anchors; uniform support destination excluding only identical canonical ID. Graph-neighbor and same-family negatives remain legal.',
    labels='1638 binary ones then14746 binary zeros, one arithmetic event mean; retain all multiplicities.',
    transaction='next constructs a pending pack; commit advances counters only after every required model update succeeds; failed in-memory state is not resumable.')


def variable_uniform(bounds,update,stage_id,kind,*,maximum_attempts=10000):
    if (bounds.dtype!=torch.int64 or bounds.ndim!=1 or not len(bounds) or
        bool(((bounds<1)|(bounds>1<<32)).any()) or type(update) is not int or not 0<=update<=MASK or
        stage_id not in (0,1) or kind not in (0,1) or
        type(maximum_attempts) is not int or not 1<=maximum_attempts<=10000):
        raise ValueError('Exact P4 variable-bound Philox draw required')
    out=torch.empty_like(bounds);attempts=torch.zeros_like(bounds);pending=torch.arange(len(bounds),device=bounds.device)
    for retry in range(maximum_attempts):
        if not len(pending):return out,attempts
        counter=torch.zeros((len(pending),4),dtype=torch.int64,device=bounds.device)
        counter[:,0]=update;counter[:,1]=pending;counter[:,2]=kind;counter[:,3]=retry
        word=philox4x32(counter,(20261030,stage_id))[:,0]
        current=bounds[pending];limit=(1<<32)-((1<<32)%current);accepted=word<limit
        out[pending[accepted]]=word[accepted]%current[accepted];attempts[pending]+=1
        pending=pending[~accepted]
    if len(pending):raise RuntimeError('P4 integer rejection guard exhausted; no replacement event or cursor advance')
    return out,attempts


@dataclass
class Pack:
    left:torch.Tensor
    right:torch.Tensor
    labels:torch.Tensor
    positive_edge_rows:torch.Tensor
    negative_directed_conflict:torch.Tensor
    negative_reverse_conflict:torch.Tensor
    draw_attempts:dict
    update:int
    stage:str

    def digest(self,ordered_ids):
        digest=hashlib.sha256(b'P4-uniform-anchor-binary-events-v1\0')
        digest.update(self.stage.encode()+b'\0'+str(self.update).encode()+b'\0')
        for name,value in [('left_ids',ordered_ids[self.left]),('right_ids',ordered_ids[self.right]),
            ('labels',self.labels),('positive_edge_rows',self.positive_edge_rows),
            ('negative_directed_conflict',self.negative_directed_conflict),('negative_reverse_conflict',self.negative_reverse_conflict)]:
            value=value.detach().cpu().contiguous()
            digest.update(name.encode()+b'\0'+str(value.dtype).encode()+b'\0'+str(tuple(value.shape)).encode()+b'\0')
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()


class Events:
    def __init__(self,offsets,targets,ordered_ids,*,stage,identity):
        if stage not in POLICY['stage_ids']:raise ValueError('P4 warm/residual stage required')
        if offsets.dtype!=torch.int64 or targets.dtype!=torch.int64 or ordered_ids.dtype!=torch.int64:
            raise ValueError('Exact int64 CSR and unique canonical IDs required')
        if offsets.ndim!=1 or targets.ndim!=1 or ordered_ids.ndim!=1 or not len(targets):raise ValueError('Nonempty one-dimensional CSR required')
        self.n=len(ordered_ids)
        if not 2<=self.n<=1<<32 or len(offsets)!=self.n+1 or len(torch.unique(ordered_ids))!=self.n:
            raise ValueError('Invalid support or duplicate canonical IDs')
        if offsets.device!=targets.device or targets.device!=ordered_ids.device:raise ValueError('CSR/IDs must share a measured device')
        degree=offsets[1:]-offsets[:-1]
        if int(offsets[0])!=0 or int(offsets[-1])!=len(targets) or bool((degree<0).any()) or bool(((targets<0)|(targets>=self.n)).any()):
            raise ValueError('Invalid inherited CSR boundaries/endpoints')
        # Bounded validation chunks avoid an additional full edge-source array.
        for begin in range(0,len(targets),1048576):
            end=min(begin+1048576,len(targets));positions=torch.arange(begin,end,device=targets.device)
            source=torch.searchsorted(offsets[1:],positions,right=True)
            if bool((source==targets[begin:end]).any()):raise ValueError('Self relation in the nonself positive CSR')
            if begin:
                prior_source=int(torch.searchsorted(offsets[1:],torch.tensor(begin-1,device=targets.device),right=True))
                if prior_source==int(source[0]) and int(targets[begin-1])>=int(targets[begin]):raise ValueError('Unsorted/duplicate directed neighbor across chunk')
            if len(source)>1 and bool(((source[1:]==source[:-1])&(targets[begin+1:end]<=targets[begin:end-1])).any()):
                raise ValueError('Unique source/target-sorted original CSR required')
        self.offsets=offsets;self.targets=targets;self.ids=ordered_ids;self.degree=degree
        self.positive_rows=torch.nonzero(degree>0,as_tuple=True)[0]
        if not len(self.positive_rows):raise ValueError('No positive-degree source anchor')
        self.search_steps=max(1,math.ceil(math.log2(int(degree.max())+1)))
        self.stage=stage;self.stage_id=POLICY['stage_ids'][stage]
        self.identity=json.loads(json.dumps(identity,sort_keys=True,allow_nan=False))
        self.generator=torch.Generator(device='cpu').manual_seed(20261030+self.stage_id)
        self.permutation=None;self.position=0;self.cycles_started=0
        self.successful_updates=0;self.pending=None;self.healthy=True;self.hash_chain=hashlib.sha256(b'P4-accepted-events-v1\0').hexdigest()
        self.anchor_counts=torch.zeros(self.n,dtype=torch.int64,device=targets.device)
        self.positive_endpoint_counts=torch.zeros_like(self.anchor_counts);self.negative_endpoint_counts=torch.zeros_like(self.anchor_counts)
        self.edge_counts=torch.zeros(len(targets),dtype=torch.int64,device=targets.device)
        self.directed_conflicts=0;self.reverse_conflicts=0;self.union_conflicts=0;self.total_pair_events=0
        self.versions=(offsets._version,targets._version,ordered_ids._version)

    def check_bound(self):
        if self.versions!=(self.offsets._version,self.targets._version,self.ids._version):
            raise RuntimeError('Bound inherited graph/IDs mutated')

    def anchors(self,count):
        chunks=[];remaining=count
        while remaining:
            if self.permutation is None or self.position==len(self.positive_rows):
                self.permutation=torch.randperm(len(self.positive_rows),generator=self.generator,device='cpu')
                self.position=0;self.cycles_started+=1
            take=min(remaining,len(self.positive_rows)-self.position)
            selection=self.permutation[self.position:self.position+take].to(self.targets.device)
            chunks.append(self.positive_rows[selection]);self.position+=take;remaining-=take
        return torch.cat(chunks)

    def has_edge(self,left,right):
        lo=self.offsets[left].clone();end=self.offsets[left+1];hi=end.clone()
        for _ in range(self.search_steps):
            mid=(lo+hi)//2;value=self.targets[mid.clamp_max(len(self.targets)-1)];active=lo<hi
            lo=torch.where(active&(value<right),mid+1,lo);hi=torch.where(active&(value>=right),mid,hi)
        return (lo<end)&(self.targets[lo.clamp_max(len(self.targets)-1)]==right)

    def next(self):
        self.check_bound()
        if self.pending is not None or not self.healthy:raise RuntimeError('An uncommitted or failed P4 pack cannot be replaced')
        self.healthy=False
        anchor=self.anchors(1638)
        neighbor,pa=variable_uniform(self.degree[anchor],self.successful_updates,self.stage_id,0)
        edge=self.offsets[anchor]+neighbor;positive_right=self.targets[edge]
        reused=torch.arange(14746,device=self.targets.device)%1638;negative_left=anchor[reused]
        destination,na=variable_uniform(torch.full_like(negative_left,self.n-1),self.successful_updates,self.stage_id,1)
        negative_right=destination+(destination>=negative_left).to(torch.int64)
        pack=Pack(torch.cat((anchor,negative_left)),torch.cat((positive_right,negative_right)),
            torch.cat((torch.ones(1638,device=self.targets.device),torch.zeros(14746,device=self.targets.device))).float(),
            edge,self.has_edge(negative_left,negative_right),self.has_edge(negative_right,negative_left),
            dict(positive=pa,negative=na),self.successful_updates,self.stage)
        self.pending=(pack,pack.digest(self.ids));return pack

    def commit(self):
        self.check_bound()
        if self.pending is None:raise RuntimeError('No P4 pack to commit')
        pack,digest=self.pending
        # Consume the commit token before any validation or counter mutation.
        # A failed commit cannot be retried on a partially updated in-memory ledger.
        self.pending=None
        if pack.digest(self.ids)!=digest:raise RuntimeError('Pending P4 scientific events changed before commit')
        # The complete schedule permits fewer than22e9 endpoint increments,
        # far below int64. Guard the horizon instead of silently overflowing.
        if self.successful_updates>=650874:raise ValueError('P4 schedule horizon exceeded')
        ones=torch.ones(1638,dtype=torch.int64,device=self.targets.device)
        self.anchor_counts.index_add_(0,pack.left[:1638],ones)
        self.positive_endpoint_counts.index_add_(0,torch.cat((pack.left[:1638],pack.right[:1638])),torch.ones(3276,dtype=torch.int64,device=self.targets.device))
        self.negative_endpoint_counts.index_add_(0,torch.cat((pack.left[1638:],pack.right[1638:])),torch.ones(29492,dtype=torch.int64,device=self.targets.device))
        self.edge_counts.index_add_(0,pack.positive_edge_rows,ones)
        self.directed_conflicts+=int(pack.negative_directed_conflict.sum());self.reverse_conflicts+=int(pack.negative_reverse_conflict.sum())
        self.union_conflicts+=int((pack.negative_directed_conflict|pack.negative_reverse_conflict).sum())
        self.total_pair_events+=16384;self.successful_updates+=1
        self.hash_chain=hashlib.sha256(bytes.fromhex(self.hash_chain)+bytes.fromhex(digest)).hexdigest()
        self.pending=None;self.healthy=True;return digest

    def state_dict(self):
        if self.pending is not None or not self.healthy:raise RuntimeError('Cannot checkpoint an uncommitted or failed P4 pack')
        return dict(schema='p4-uniform-anchor-events-v1',identity=self.identity,policy=POLICY,stage=self.stage,
            successful_updates=self.successful_updates,permutation=self.permutation,position=self.position,cycles_started=self.cycles_started,
            generator=self.generator.get_state(),hash_chain=self.hash_chain,
            anchor_counts=self.anchor_counts,positive_endpoint_counts=self.positive_endpoint_counts,
            negative_endpoint_counts=self.negative_endpoint_counts,edge_counts=self.edge_counts,
            directed_conflicts=self.directed_conflicts,reverse_conflicts=self.reverse_conflicts,
            union_conflicts=self.union_conflicts,total_pair_events=self.total_pair_events)

    def load_state_dict(self,state):
        self.check_bound()
        if self.pending is not None or not self.healthy or self.successful_updates!=0:raise ValueError('Resume into a fresh exact stream only')
        # A rejected restore can have partially copied diagnostic state.
        # Poison the fresh instance until every check and installation succeeds.
        self.healthy=False
        if state['schema']!='p4-uniform-anchor-events-v1' or state['identity']!=self.identity or state['policy']!=POLICY or state['stage']!=self.stage:
            raise ValueError('Resume event identity/policy differs')
        if type(state['successful_updates']) is not int or not 0<=state['successful_updates']<=650874:
            raise ValueError('Invalid successful P4 cursor')
        if any(type(state[name]) is not int or state[name]<0 for name in ('position','cycles_started','total_pair_events')):
            raise ValueError('Exact nonnegative integer cycle/event counters required')
        if state['position']>len(self.positive_rows):raise ValueError('Anchor-cycle position exceeds its exact population')
        for name in ('anchor_counts','positive_endpoint_counts','negative_endpoint_counts','edge_counts'):
            value=state[name];expected=getattr(self,name)
            if value.dtype!=torch.int64 or value.shape!=expected.shape or bool((value<0).any()):raise ValueError('Invalid exposure counter '+name)
            setattr(self,name,value.to(expected.device).clone())
        u=state['successful_updates']
        if (int(self.anchor_counts.sum())!=1638*u or int(self.edge_counts.sum())!=1638*u or
            int(self.positive_endpoint_counts.sum())!=3276*u or int(self.negative_endpoint_counts.sum())!=29492*u or state['total_pair_events']!=16384*u):
            raise ValueError('Resume exposure totals differ from committed events')
        permutation=state['permutation'];size=len(self.positive_rows)
        if permutation is None:
            if u!=0 or state['position']!=0 or state['cycles_started']!=0:raise ValueError('Missing noninitial anchor permutation')
        elif (permutation.dtype!=torch.int64 or permutation.shape!=(size,) or
              not torch.equal(torch.sort(permutation.cpu()).values,torch.arange(size)) or
              not 0<state['position']<=size or state['cycles_started']<1 or
              (state['cycles_started']-1)*size+state['position']!=1638*u):
            raise ValueError('Resume shuffled-cycle identity differs')
        for name in ('successful_updates','position','cycles_started','hash_chain','directed_conflicts','reverse_conflicts','union_conflicts','total_pair_events'):
            setattr(self,name,state[name])
        if any(type(getattr(self,n)) is not int or not 0<=getattr(self,n)<=14746*u for n in ('directed_conflicts','reverse_conflicts','union_conflicts')):
            raise ValueError('Invalid false-negative conflict count')
        if not max(self.directed_conflicts,self.reverse_conflicts)<=self.union_conflicts<=self.directed_conflicts+self.reverse_conflicts:
            raise ValueError('Inconsistent directed/reverse conflict union')
        if not isinstance(self.hash_chain,str) or len(bytes.fromhex(self.hash_chain))!=32:raise ValueError('Invalid accepted-event chain')
        self.permutation=None if permutation is None else permutation.cpu().clone()
        self.generator.set_state(state['generator'].cpu())
        self.healthy=True
