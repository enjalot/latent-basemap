"""Uninstalled P2 R1 prospective counter-hash root-event law.

No corpus discovery, graphs, numerical execution or CLI. The root sampler
uses the original existing weighted edges and uniform nonself negatives;
it must not inherit P1's anchor/family/complement law. All arrays are owned
CPU copies. Immutable roles, graph provenance and full preprocessing are
obligations of the eventual supervised producer, not inferred here.
"""
from __future__ import annotations
import hashlib
import struct
import copy
from types import MappingProxyType
import numpy as np

PROTOCOL=b'P2-R1-counter-sha256-v1\0'
ROOT_SEED=2026103002
EVENTS=16384
POSITIVE=1638
NEGATIVE=14746
U64=1<<64


def integer(value,label,minimum=0,maximum=U64-1):
    if type(value) is not int or not minimum<=value<=maximum:
        raise ValueError('Native bounded integer required: '+label)
    return value


def word(role,seed,update,event,endpoint,attempt):
    """First64 SHA256 bits interpreted LE, versioned length-delimited role."""
    if type(role) is not str or not role or '\0' in role:raise ValueError('Explicit nonempty UTF8 role required')
    tag=role.encode('utf-8')
    if len(tag)>65535:raise ValueError('Role too long')
    args=[integer(v,k) for k,v in zip(('seed','update','event','endpoint','attempt'),(seed,update,event,endpoint,attempt))]
    digest=hashlib.sha256(PROTOCOL+struct.pack('<H',len(tag))+tag+struct.pack('<5Q',*args)).digest()
    return int.from_bytes(digest[:8],'little')


def uniform_index(size,role,seed,update,event,endpoint,*,attempt=0):
    integer(size,'size',1);integer(attempt,'attempt')
    limit=U64-U64%size
    while True:
        value=word(role,seed,update,event,endpoint,attempt)
        next_attempt=integer(attempt+1,'next_attempt')
        if value<limit:return value%size,next_attempt
        attempt=next_attempt


def owned(value,dtype,ndim,label):
    array=np.asarray(value)
    if array.dtype!=np.dtype(dtype) or array.ndim!=ndim:raise ValueError('Exact dtype/shape required: '+label)
    # Immutable bytes backing prevents ordinary setflags(write=True) aliases.
    raw=np.ascontiguousarray(array).tobytes()
    return np.frombuffer(raw,dtype=np.dtype(dtype)).reshape(array.shape)


def digest_array(value):
    h=hashlib.sha256();h.update(str(value.dtype).encode());h.update(struct.pack('<Q',value.ndim))
    for size in value.shape:h.update(struct.pack('<Q',size))
    h.update(memoryview(np.ascontiguousarray(value)).cast('B'));return h.hexdigest()


class RootLaw:
    """Frozen ascending stable IDs and unique lexicographic directed edges.

    Endpoints index ordered_ids. Producer must sort by those IDs before
    construction. The law rejects self edges/nonpositive weights and does
    not delete or renormalize an inherited edge implicitly. Any required
    original-graph canonicalization needs its own registered receipt.
    """
    def __init__(self,ordered_ids,edge_sources,edge_targets,edge_weights,*,identity):
        if not isinstance(identity,dict) or not identity:raise ValueError('Exact graph/role identity required')
        self.identity=copy.deepcopy(identity)
        self.ids=owned(ordered_ids,'uint64',1,'ordered stable IDs')
        self.a=owned(edge_sources,'uint32',1,'sources');self.b=owned(edge_targets,'uint32',1,'targets')
        self.weights=owned(edge_weights,'float32',1,'original weights')
        n=len(self.ids);m=len(self.a)
        if n<2 or n>2**32 or not m or len(self.b)!=m or len(self.weights)!=m:raise ValueError('Invalid population/edge shape')
        if np.any(self.ids[1:]<=self.ids[:-1]):raise ValueError('Unique ascending stable IDs required')
        if np.any(self.a>=n) or np.any(self.b>=n) or np.any(self.a==self.b):raise ValueError('Original endpoints invalid/self')
        if not np.isfinite(self.weights).all() or np.any(self.weights<=0):raise ValueError('Positive finite original weights required')
        if np.any((self.a[1:]<self.a[:-1])|((self.a[1:]==self.a[:-1])&(self.b[1:]<=self.b[:-1]))):
            raise ValueError('Unique directed edges in canonical ID order required')
        self.cdf=np.cumsum(self.weights,dtype=np.float64)
        total=float(self.cdf[-1])
        if not np.isfinite(total) or total<=0:raise ValueError('Invalid FP64 total edge mass')
        self.cdf/=total;self.cdf[-1]=1.
        previous=np.r_[0.,self.cdf[:-1]];mass=self.cdf-previous
        if not np.isfinite(self.cdf).all() or np.any(mass<0):raise ValueError('Invalid nonmonotone finite CDF')
        grid=np.ceil(self.cdf*2.**53)-np.ceil(previous*2.**53);unreachable=grid==0;plateau=mass==0
        original_total=float(self.weights.sum(dtype=np.float64))
        self.cdf_metadata=dict(original_weight_dtype='float32',accumulation='canonical-order numpy.cumsum float64 then divide total; last1',
            original_total_weight=total,minimum_finite_mass=float(mass.min()),weighted_sampling_only=True,
            zero_finite_increments=int(plateau.sum()),zero_increment_original_weight_fraction=float(self.weights[plateau].sum(dtype=np.float64)/original_total),
            unreachable_on_53bit_grid=int(unreachable.sum()),unreachable_original_weight_fraction=float(self.weights[unreachable].sum(dtype=np.float64)/original_total),
            effective_law='Original FP64 canonical CDF and53bit inverse-CDF searchright; finite-grid approximation, not exact real-valued proportional probabilities.',
            preservation='All original edges, FP32 weights and exposure denominators retained; no epsilon, nextafter, filter, normalization change or precision change.')
        self.cdf=owned(self.cdf,'float64',1,'finite CDF')
        self.keys=owned((self.a.astype(np.uint64)<<np.uint64(32))|self.b.astype(np.uint64),'uint64',1,'ordered edge keys')
        self.bindings={name:digest_array(value) for name,value in [('ids',self.ids),('sources',self.a),('targets',self.b),('original_weights',self.weights),('finite_cdf',self.cdf)]}

    def source_neighbor(self,a,b):
        """Diagnostic only: either original directed edge, never filtering."""
        forward=(a.astype(np.uint64)<<np.uint64(32))|b.astype(np.uint64)
        backward=(b.astype(np.uint64)<<np.uint64(32))|a.astype(np.uint64)
        def contains(keys):
            position=np.searchsorted(self.keys,keys,side='left')
            clipped=np.minimum(position,len(self.keys)-1)
            return (position<len(self.keys))&(self.keys[clipped]==keys)
        return contains(forward)|contains(backward)

    def events(self,successful_update):
        update=integer(successful_update,'successful_update')
        a=np.empty(EVENTS,np.uint32);b=np.empty(EVENTS,np.uint32);edge=np.full(EVENTS,-1,np.int64)
        attempts=0
        for event in range(POSITIVE):
            u=(word('root/positive-edge',ROOT_SEED,update,event,0,0)>>11)/2.**53
            index=int(np.searchsorted(self.cdf,u,side='right'))
            if index>=len(self.cdf):raise RuntimeError('Positive finite-CDF draw outside range')
            a[event]=self.a[index];b[event]=self.b[index];edge[event]=index
        for event in range(POSITIVE,EVENTS):
            first,used=uniform_index(len(self.ids),'root/negative-first',ROOT_SEED,update,event,0)
            attempts+=used;counter=0
            while True:
                second,next_counter=uniform_index(len(self.ids),'root/negative-second',ROOT_SEED,update,event,1,attempt=counter)
                attempts+=next_counter-counter;counter=next_counter
                if first!=second:break
            a[event]=first;b[event]=second
        labels=np.zeros(EVENTS,np.float32);labels[:POSITIVE]=1
        effective=np.ones(EVENTS,np.float32);charts=np.full(EVENTS,-1,np.int32)
        ids_a=self.ids[a].copy();ids_b=self.ids[b].copy()
        payload=(PROTOCOL+b'ordered-root-pack-v1\0'+struct.pack('<QQ',ROOT_SEED,update)
            +np.asarray(ids_a,dtype='<u8').tobytes()+np.asarray(ids_b,dtype='<u8').tobytes()
            +np.asarray(labels,dtype='<f4').tobytes()+np.asarray(effective,dtype='<f4').tobytes()
            +np.asarray(charts,dtype='<i4').tobytes())
        pack=dict(update=update,a=a,b=b,ids_a=ids_a,ids_b=ids_b,label=labels,effective_weight=effective,
                  requested_chart=charts,original_edge_index=edge,event_sha256=hashlib.sha256(payload).hexdigest(),
                  uniform_word_attempts=attempts,negative_source_neighbor_count=int(self.source_neighbor(a[POSITIVE:],b[POSITIVE:]).sum()))
        for key,value in list(pack.items()):
            if isinstance(value,np.ndarray):pack[key]=owned(value,value.dtype,1,key)
        return MappingProxyType(pack)


def validate_pack(law,pack,update,internal_digest):
    """Reauthenticate actual training payload and exposure metadata at commit."""
    if pack['update']!=update or type(pack['update']) is not int:raise ValueError('Pending update differs')
    dtypes={'a':'uint32','b':'uint32','ids_a':'uint64','ids_b':'uint64','label':'float32',
            'effective_weight':'float32','requested_chart':'int32','original_edge_index':'int64'}
    for key,dtype in dtypes.items():
        value=pack[key]
        if not isinstance(value,np.ndarray) or value.dtype!=np.dtype(dtype) or value.shape!=(EVENTS,):raise ValueError('Changed event field: '+key)
    a,b=pack['a'],pack['b']
    if np.any(a>=len(law.ids)) or np.any(b>=len(law.ids)) or np.any(a==b):raise ValueError('Invalid actual endpoints')
    if not np.array_equal(pack['ids_a'],law.ids[a]) or not np.array_equal(pack['ids_b'],law.ids[b]):raise ValueError('Actual endpoint-to-ID mapping changed')
    if (not np.all(pack['label'][:POSITIVE]==1) or not np.all(pack['label'][POSITIVE:]==0)
        or not np.all(pack['effective_weight']==1) or not np.all(pack['requested_chart']==-1)):raise ValueError('Scientific labels/weights/charts changed')
    e=pack['original_edge_index'][:POSITIVE]
    if np.any(e<0) or np.any(e>=len(law.a)) or not np.all(pack['original_edge_index'][POSITIVE:]==-1):raise ValueError('Invalid positive edge identity')
    if not np.array_equal(a[:POSITIVE],law.a[e]) or not np.array_equal(b[:POSITIVE],law.b[e]):raise ValueError('Positive edge endpoints changed')
    payload=(PROTOCOL+b'ordered-root-pack-v1\0'+struct.pack('<QQ',ROOT_SEED,update)
        +np.asarray(pack['ids_a'],dtype='<u8').tobytes()+np.asarray(pack['ids_b'],dtype='<u8').tobytes()
        +np.asarray(pack['label'],dtype='<f4').tobytes()+np.asarray(pack['effective_weight'],dtype='<f4').tobytes()
        +np.asarray(pack['requested_chart'],dtype='<i4').tobytes())
    digest=hashlib.sha256(payload).hexdigest()
    if digest!=internal_digest or pack['event_sha256']!=internal_digest:raise ValueError('Generated scientific payload changed')
    noise=integer(pack['negative_source_neighbor_count'],'noise')
    attempts=integer(pack['uniform_word_attempts'],'attempts')
    if noise!=int(law.source_neighbor(a[POSITIVE:],b[POSITIVE:]).sum()) or attempts<2*NEGATIVE:raise ValueError('Diagnostic metadata changed')
    return digest


class RootStream:
    """Commit-only counters; failed transitions poison this instance.

    The caller restores its last committed model/Adam state and constructs a
    fresh stream after transition failure. No partially changed counter or
    hash context can be reused. A model numerical failure before commit keeps
    the same immutable pending event; the trainer permits that retry once.
    """
    def __init__(self,law):
        if not isinstance(law,RootLaw):raise ValueError('Frozen root law required')
        self.law=law;self.successful_updates=0;self.pending=None;self._pending_digest=None;self._pending_metadata=None
        self.failed=False;self.failure=None
        self.tape_hash=hashlib.sha256();self.hash_chain='0'*64;self.first=None;self.last=None
        self.positive_counts=np.zeros(len(law.ids),np.uint64);self.edge_counts=np.zeros(len(law.a),np.uint64)
        self.negative_source_neighbor_count=0;self.uniform_word_attempts=0

    def healthy(self):
        if self.failed:raise RuntimeError('Failed P2 stream requires fresh committed-state restoration')

    def poison(self,error):
        self.failed=True;self.failure=dict(type=type(error).__name__,message=str(error),in_memory_state_resumable=False)

    def next(self):
        self.healthy()
        try:
            if self.pending is None:
                self.pending=self.law.events(self.successful_updates)
                self._pending_digest=self.pending['event_sha256']
                self._pending_metadata=(self.pending['negative_source_neighbor_count'],self.pending['uniform_word_attempts'],digest_array(self.pending['original_edge_index']))
            return self.pending
        except BaseException as error:self.poison(error);raise

    def commit(self,pack):
        self.healthy()
        try:
            if pack is not self.pending or pack is None:raise ValueError('Exact pending successful event pack required')
            digest=validate_pack(self.law,pack,self.successful_updates,self._pending_digest)
            if self._pending_metadata!=(pack['negative_source_neighbor_count'],pack['uniform_word_attempts'],digest_array(pack['original_edge_index'])):raise ValueError('Generated diagnostic metadata changed')
            raw=bytes.fromhex(digest)
            self.tape_hash.update(raw);self.hash_chain=hashlib.sha256(bytes.fromhex(self.hash_chain)+raw).hexdigest()
            if self.first is None:self.first=digest
            self.last=digest
            np.add.at(self.positive_counts,pack['a'][:POSITIVE],1);np.add.at(self.positive_counts,pack['b'][:POSITIVE],1)
            np.add.at(self.edge_counts,pack['original_edge_index'][:POSITIVE],1)
            self.negative_source_neighbor_count+=pack['negative_source_neighbor_count'];self.uniform_word_attempts+=pack['uniform_word_attempts']
            self.successful_updates+=1;self.pending=None;self._pending_digest=None;self._pending_metadata=None
            return raw
        except BaseException as error:self.poison(error);raise

    def state_dict(self):
        self.healthy()
        if self.pending is not None:raise ValueError('Only committed boundaries may serialize')
        return dict(schema='p2-root-counter-stream-v2',protocol=PROTOCOL.decode(),seed=ROOT_SEED,identity=copy.deepcopy(self.law.identity),
            bindings=dict(self.law.bindings),successful_updates=self.successful_updates,accepted_tape_bytes=32*self.successful_updates,
            accepted_tape_sha256=self.tape_hash.hexdigest(),hash_chain=self.hash_chain,first_batch_sha256=self.first,last_batch_sha256=self.last,
            positive_counts=self.positive_counts.copy(),edge_counts=self.edge_counts.copy(),
            negative_source_neighbor_count=self.negative_source_neighbor_count,uniform_word_attempts=self.uniform_word_attempts)

    def restore(self,state,tape_bytes):
        self.healthy()
        try:
            if self.successful_updates or self.pending is not None:raise ValueError('Fresh stream restore only')
            expected=set(self.state_dict())
            if set(state)!=expected or state['schema']!='p2-root-counter-stream-v2' or state['protocol']!=PROTOCOL.decode() or integer(state['seed'],'seed')!=ROOT_SEED:
                raise ValueError('Exact versioned root state required')
            if state['identity']!=self.law.identity or state['bindings']!=self.law.bindings:raise ValueError('Root source/event identity changed')
            count=integer(state['successful_updates'],'successful_updates');size=integer(state['accepted_tape_bytes'],'accepted_tape_bytes')
            if type(tape_bytes) is not bytes or size!=32*count or len(tape_bytes)!=size:raise ValueError('Exact complete committed tape required')
            observed=hashlib.sha256(tape_bytes)
            if observed.hexdigest()!=state['accepted_tape_sha256']:raise ValueError('Committed tape digest changed')
            chain='0'*64
            for begin in range(0,size,32):chain=hashlib.sha256(bytes.fromhex(chain)+tape_bytes[begin:begin+32]).hexdigest()
            first=tape_bytes[:32].hex() if count else None;last=tape_bytes[-32:].hex() if count else None
            if chain!=state['hash_chain'] or first!=state['first_batch_sha256'] or last!=state['last_batch_sha256']:raise ValueError('Cumulative event witness changed')
            positive=owned(state['positive_counts'],'uint64',1,'positive_counts');edges=owned(state['edge_counts'],'uint64',1,'edge_counts')
            if positive.shape!=(len(self.law.ids),) or edges.shape!=(len(self.law.a),):raise ValueError('Exposure counter shape changed')
            if sum(map(int,positive))!=2*POSITIVE*count or sum(map(int,edges))!=POSITIVE*count:raise ValueError('Exposure counters differ from committed work')
            noise=integer(state['negative_source_neighbor_count'],'noise');attempts=integer(state['uniform_word_attempts'],'attempts')
            if noise>NEGATIVE*count or attempts<2*NEGATIVE*count:raise ValueError('Invalid committed diagnostic counters')
            # Complete all allocating operations before state publication. Any
            # exception still poisons the instance, including injected errors.
            positive=np.array(positive,copy=True);edges=np.array(edges,copy=True)
            self.successful_updates=count;self.tape_hash=observed;self.hash_chain=chain;self.first=first;self.last=last
            self.positive_counts=positive;self.edge_counts=edges
            self.negative_source_neighbor_count=noise;self.uniform_word_attempts=attempts
        except BaseException as error:self.poison(error);raise
