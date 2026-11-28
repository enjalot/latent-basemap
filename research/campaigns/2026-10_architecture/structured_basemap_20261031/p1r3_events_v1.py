"""P1R3 registered weighted directed events and exact finite complements."""
import hashlib
import numpy as np
from numba import njit


def stage_key(role_sha,stage):
    payload=b'P1R3-capacity-feedback-v1\0'+bytes.fromhex(role_sha)+b'\0'+stage.encode()+(1729).to_bytes(8,'little')
    raw=hashlib.sha256(payload).digest()[:8]
    return int.from_bytes(raw[:4],'little'),int.from_bytes(raw[4:],'little')


@njit(cache=False,fastmath=False,parallel=False)
def bits53(update,slot,retry,variate,k0,k1):
    mask=np.uint64(0xffffffff);c0=np.uint64(update);c1=np.uint64(slot);c2=np.uint64(retry);c3=np.uint64(variate);a=np.uint64(k0);b=np.uint64(k1)
    for _ in range(10):
        x=c0*np.uint64(0xD2511F53);y=c2*np.uint64(0xCD9E8D57)
        c0,c1,c2,c3=((y>>np.uint64(32))^c1^a)&mask,y&mask,((x>>np.uint64(32))^c3^b)&mask,x&mask
        a=(a+np.uint64(0x9E3779B9))&mask;b=(b+np.uint64(0xBB67AE85))&mask
    return ((c0>>np.uint64(5))<<np.uint64(26))|(c1>>np.uint64(6))


@njit(cache=False,fastmath=False,parallel=False)
def integer(update,slot,proposal,variate,bound,k0,k1):
    if bound<=0:raise ValueError('Nonpositive uniform bound')
    limit=np.uint64(((1<<53)//bound)*bound)
    for rejection in range(65536):
        value=bits53(update,slot,proposal*65536+rejection,variate,k0,k1)
        if value<limit:return np.int64(value%np.uint64(bound)),rejection+1
    raise FloatingPointError('Finite integer rejection guard exhausted')


@njit(cache=False,fastmath=False,parallel=False)
def uniform(update,slot,proposal,variate,k0,k1):
    return np.float64(bits53(update,slot,proposal*65536,variate,k0,k1))/(1<<53)


@njit(cache=False,fastmath=False,parallel=False)
def forbidden(anchor,other,families,offset,target):
    if anchor==other or families[anchor]==families[other]:return True
    lo=offset[anchor];hi=offset[anchor+1]
    while lo<hi:
        middle=(lo+hi)//2
        if target[middle]<other:lo=middle+1
        else:hi=middle
    return lo<offset[anchor+1] and target[lo]==other


@njit(cache=False,fastmath=False,parallel=False)
def legal_negative(update,slot,variate,anchor,members,families,offset,target,k0,k1):
    attempts=0
    for proposal in range(64):
        pos,used=integer(update,slot,proposal,variate,len(members),k0,k1);attempts+=used;candidate=members[pos]
        if not forbidden(anchor,candidate,families,offset,target):return candidate,attempts,False
    # Exact stable-ID complement, including tiny/empty windows. No redraw of
    # the requested anchor or window, and no rejection-conditioned weighting.
    legal=np.empty(len(members),np.int64);n=0
    for candidate in members:
        if not forbidden(anchor,candidate,families,offset,target):legal[n]=candidate;n+=1
    if n==0:return np.int64(-1),attempts,True
    pos,used=integer(update,slot,64,variate,n,k0,k1)
    return legal[pos],attempts+used,True


@njit(cache=False,fastmath=False,parallel=False)
def code_pack(update,original_left,original_right,ordinals,threshold,alias,members,families,offset,target,k0,k1):
    left=np.empty(1024,np.int64);right=np.empty(1024,np.int64);edges=np.empty(1024,np.int64);negative=np.empty((1024,16),np.int64);attempts=np.zeros((1024,18),np.int32);fallback=np.zeros((1024,16),np.bool_)
    for slot in range(1024):
        col,used=integer(update,slot,0,0,len(ordinals),k0,k1);attempts[slot,0]=used
        which=col if uniform(update,slot,0,1,k0,k1)<threshold[col] else alias[col]
        edge=ordinals[which];edges[slot]=edge;left[slot]=original_left[edge];right[slot]=original_right[edge]
        for neg in range(16):
            negative[slot,neg],attempts[slot,neg+2],fallback[slot,neg]=legal_negative(update,slot,neg+2,left[slot],members,families,offset,target,k0,k1)
    return left,right,negative,edges,attempts,fallback


@njit(cache=False,fastmath=False,parallel=False)
def uniform_pack(update,n,k0,k1):
    rows=np.empty(1024,np.int64)
    for slot in range(1024):rows[slot]=integer(update,slot,0,0,n,k0,k1)[0]
    return rows


def digest(stage,update,ids,arrays):
    h=hashlib.sha256(b'P1R3-event-pack-v1\0'+stage.encode()+int(update).to_bytes(8,'little'))
    for name,value in arrays.items():
        value=np.asarray(value);h.update(name.encode()+b'\0');h.update(str(value.dtype).encode()+b'\0');h.update(np.asarray(value.shape,dtype='<u8').tobytes());h.update(np.ascontiguousarray(value.astype(value.dtype.newbyteorder('<'),copy=False)).tobytes())
    return h.hexdigest()


@njit(cache=False,fastmath=False,parallel=False)
def node_edge_index(path,left,right,ordinals,weights):
    counts=np.zeros((4,len(path)),np.int32)
    for ordinal in ordinals:
        a=left[ordinal];b=right[ordinal]
        for depth in range(4):
            node=path[a,depth]
            if node==path[b,depth]:counts[depth,a]+=1
    offsets=np.empty((4,len(path)+1),np.int64);base=0
    for depth in range(4):
        offsets[depth,0]=base
        for row in range(len(path)):offsets[depth,row+1]=offsets[depth,row]+counts[depth,row]
        base=offsets[depth,-1]
    index=np.empty(base,np.uint32);cursor=offsets[:,:-1].copy();mass=np.zeros((4,len(path)),np.float64)
    for ordinal in ordinals:
        a=left[ordinal];b=right[ordinal]
        for depth in range(4):
            node=path[a,depth]
            if node==path[b,depth]:index[cursor[depth,a]]=ordinal;cursor[depth,a]+=1;mass[depth,a]+=np.float64(weights[ordinal])
    return offsets,index,mass


@njit(cache=False,fastmath=False,parallel=False)
def segmented_alias(offsets,index,weights,mass):
    threshold=np.ones(len(index),np.float64);alias=np.arange(len(index),dtype=np.int32)
    for depth in range(4):
        for row in range(mass.shape[1]):
            start=offsets[depth,row];end=offsets[depth,row+1];n=end-start
            if n<2:continue
            scaled=np.empty(n,np.float64);small=np.empty(2*n,np.int32);large=np.empty(2*n,np.int32);ss=se=ls=le=0
            for i in range(n):
                scaled[i]=n*np.float64(weights[index[start+i]])/mass[depth,row]
                if scaled[i]<1:small[se]=i;se+=1
                else:large[le]=i;le+=1
            while ss<se and ls<le:
                i=small[ss];j=large[ls];ss+=1;ls+=1;threshold[start+i]=scaled[i];alias[start+i]=start+j;scaled[j]=(scaled[j]+scaled[i])-1
                if scaled[j]<0 or not np.isfinite(scaled[j]):raise FloatingPointError('Invalid node alias remainder')
                if scaled[j]<1:small[se]=j;se+=1
                else:large[le]=j;le+=1
    return threshold,alias


@njit(cache=False,fastmath=False,parallel=False)
def head_pack(update,chosen_nodes,chosen_anchors,incidence_count,edge_offsets,edge_index,edge_mass,edge_threshold,edge_alias,right_edges,members,member_offsets,node_threshold,node_alias,depth_mass,families,exclude_offsets,exclude_target,pk0,pk1,nk0,nk1):
    left=np.empty(6144,np.int64);right=np.empty(6144,np.int64);nodes=np.empty(6144,np.int32);depths=np.empty(6144,np.int64);importance=np.zeros(6144,np.float32);edgeordinal=np.full(6144,-1,np.int64);attempts=np.zeros(6144,np.int32);fallback=np.zeros(6144,np.bool_)
    for slot in range(1024):
        node=chosen_nodes[slot];anchor=chosen_anchors[slot];depth=0
        if node>=3:depth=1
        if node>=7:depth=2
        if node>=15:depth=3
        start=edge_offsets[depth,anchor];end=edge_offsets[depth,anchor+1];col,used=integer(update,slot,0,0,end-start,pk0,pk1);col+=start;attempts[slot]=used;selected=col if uniform(update,slot,0,1,pk0,pk1)<edge_threshold[col] else edge_alias[col]
        ordinal=edge_index[selected];left[slot]=anchor;right[slot]=right_edges[ordinal];nodes[slot]=node;depths[slot]=depth;edgeordinal[slot]=ordinal;importance[slot]=np.float32(incidence_count*.25*edge_mass[depth,anchor]/depth_mass[depth])
    for slot in range(5120):
        depth,used=integer(update,slot,0,0,4,nk0,nk1);attempts[1024+slot]+=used;start=(1<<(depth+1))-1;col,used=integer(update,slot,0,1,1<<(depth+1),nk0,nk1);attempts[1024+slot]+=used;col+=start;node=col if uniform(update,slot,0,2,nk0,nk1)<node_threshold[col] else node_alias[col]
        available=members[member_offsets[node]:member_offsets[node+1]];pos,used=integer(update,slot,0,3,len(available),nk0,nk1);attempts[1024+slot]+=used;anchor=available[pos]
        candidate,used,fb=legal_negative(update,slot,4,anchor,available,families,exclude_offsets,exclude_target,nk0,nk1);index=1024+slot;left[index]=anchor;right[index]=candidate;nodes[index]=node;depths[index]=depth;attempts[index]+=used;fallback[index]=fb;importance[index]=np.float32(candidate>=0)
    return left,right,nodes,depths,importance,edgeordinal,attempts,fallback


class IncidenceCycle:
    def __init__(self,nodes,anchors,role_sha):
        self.nodes=nodes;self.anchors=anchors;self.role_sha=role_sha;self.epoch=0;self.cursor=0;self.permutation=None;self.new_epoch()
    def new_epoch(self):
        payload=(1729).to_bytes(8,'little')+b'head-incidence-cycle\0'+self.epoch.to_bytes(8,'little')+bytes.fromhex(self.role_sha)
        self.generator=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(payload).digest(),'little')));self.permutation=self.generator.permutation(len(self.nodes));self.cursor=0
    def take(self,n=1024):
        parts=[];remaining=n
        while remaining:
            count=min(remaining,len(self.permutation)-self.cursor);parts.append(self.permutation[self.cursor:self.cursor+count]);self.cursor+=count;remaining-=count
            if self.cursor==len(self.permutation):self.epoch+=1;self.new_epoch()
        positions=np.concatenate(parts);return self.nodes[positions],self.anchors[positions]
    def state(self):return dict(epoch=self.epoch,cursor=self.cursor,permutation=self.permutation.copy(),generator=self.generator.bit_generator.state,role_sha=self.role_sha)
    def restore(self,state):
        if state['role_sha']!=self.role_sha:raise ValueError('Cycle role mismatch')
        self.epoch=state['epoch'];self.cursor=state['cursor'];self.permutation=state['permutation'].copy();self.generator.bit_generator.state=state['generator']
