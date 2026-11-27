"""UNINSTALLED P2 root-event scientific-law and committed-state fixtures.

Synthetic three-ID roles only; no corpus reads, fitting, CLI or admission.
Execution belongs to a separately reviewed bounded native cost packet.
"""
from __future__ import annotations
import copy
import hashlib
import numpy as np
from . import p2_events_v2 as event


def require(condition,message):
    if not bool(condition):raise AssertionError(message)


def rejects(call,message,types=(ValueError,RuntimeError,TypeError,IndexError,MemoryError)):
    try:call()
    except types:return
    raise AssertionError('Missing rejection: '+message)


def scalar_word(role,update,index,endpoint,attempt):
    tag=role.encode('utf-8')
    fields=(2026103022,update,index,endpoint,attempt)
    payload=b'P2-R2-counter-sha256-v1\0'+len(tag).to_bytes(2,'little')+tag
    payload+=b''.join(value.to_bytes(8,'little') for value in fields)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')


def scalar_pack(update):
    # Independent literal three-node law. No calls to RootLaw, word,
    # uniform_index, validate_pack, or NumPy sampling/histogram operations.
    left=[];right=[];edges=[];attempts=0;noise=0
    for index in range(1638):
        value=scalar_word('root/positive-edge',update,index,0,0)
        edge=0 if (value>>11)/2.**53<.25 else 1
        left.append(edge);right.append(edge+1);edges.append(edge)
    def draw(role,index,endpoint,start):
        cursor=start
        while True:
            value=scalar_word(role,update,index,endpoint,cursor);cursor+=1
            if value<(2**64-1):return value%3,cursor
    for index in range(1638,16384):
        a,used=draw('root/negative-first',index,0,0);attempts+=used
        cursor=0
        while True:
            b,end=draw('root/negative-second',index,1,cursor)
            attempts+=end-cursor;cursor=end
            if a!=b:break
        left.append(a);right.append(b);edges.append(-1)
        noise+=int(abs(a-b)==1)
    ids=(17,101,999)
    payload=b'P2-R2-counter-sha256-v1\0ordered-root-pack-v1\0'+(2026103022).to_bytes(8,'little')+update.to_bytes(8,'little')
    for endpoints in (left,right):payload+=b''.join(ids[i].to_bytes(8,'little') for i in endpoints)
    payload+=b'\0\0\x80\x3f'*1638+b'\0\0\0\0'*14746
    payload+=b'\0\0\x80\x3f'*16384+b'\xff\xff\xff\xff'*16384
    return {'a':left,'b':right,'edges':edges,'attempts':attempts,'noise':noise,'digest':hashlib.sha256(payload).hexdigest()}


def poisoned_all(stream,pack,state,tape,label):
    require(stream.failed,label+' is not poisoned')
    for name,call in [('next',stream.next),('commit',lambda:stream.commit(pack)),
                      ('state_dict',stream.state_dict),('restore',lambda:stream.restore(state,tape))]:
        rejects(call,label+'/'+name)


def tiny_law():
    return event.RootLaw(np.array([17,101,999],np.uint64),np.array([0,1],np.uint32),
        np.array([1,2],np.uint32),np.array([1.,3.],np.float32),
        identity={'fixture':'three-stable-IDs/two-original-directed-edges-v1','not_corpus':True})


def same(left,right,label):
    if isinstance(left,np.ndarray):
        require(isinstance(right,np.ndarray) and left.dtype==right.dtype and left.shape==right.shape and np.array_equal(left,right),label)
    elif isinstance(left,dict):
        require(isinstance(right,dict) and set(left)==set(right),label+' keys')
        for key in left:same(left[key],right[key],label+'/'+key)
    else:require(type(left) is type(right) and left==right,label)


def check_hash_encoding():
    # Separate scalar encoding uses integer.to_bytes, not the implementation's
    # struct packing. Cases exercise multibyte UTF8 and every counter field.
    cases=[('root/positive-edge',2026103022,0,0,0,0),
           ('root/negative-second',2026103022,81919,16383,1,7),
           ('feature/\u03c0',2**63+9,3,2**32+4,5,2**64-1)]
    for role,*fields in cases:
        encoded=role.encode('utf-8')
        payload=b'P2-R2-counter-sha256-v1\0'+len(encoded).to_bytes(2,'little')+encoded
        payload+=b''.join(value.to_bytes(8,'little') for value in fields)
        expected=int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')
        require(event.word(role,*fields)==expected,'Independent counter byte encoding differs')
    for invalid in (-1,True,1.0,2**64):
        rejects(lambda invalid=invalid:event.word('role',invalid,0,0,0,0),'counter native bounded uint64')
    for invalid in ('','bad\0role','x'*65536):
        rejects(lambda invalid=invalid:event.word(invalid,1,0,0,0,0),'role encoding')
    original=event.word
    try:
        event.word=lambda role,seed,update,index,endpoint,attempt:2**64-1 if attempt==0 else 5
        index,attempt=event.uniform_index(3,'forced-modulo-rejection',1,0,0,0)
        require(index==2 and attempt==2,'Biased modulo or rejection counter')
    finally:event.word=original
    return {'independent_encoding_cases':len(cases),'uint64_and_role_rejections':7,'modulo_rejection_witness':True}


def check_original_weight_law():
    require((event.EVENTS,event.POSITIVE,event.NEGATIVE)==(16384,1638,14746),'Literal scientific event counts changed')
    law=tiny_law();require(np.array_equal(law.cdf,np.array([.25,1.],np.float64)),'Original 1:3 edge mass changed')
    original=event.word
    def forced(role,seed,update,index,endpoint,attempt):
        if role=='root/positive-edge':return (2**62-1) if index%2==0 else 2**62
        if role=='root/negative-first':return 0
        if role=='root/negative-second':return 0 if attempt==0 else 1
        raise AssertionError('Unexpected scientific random role')
    try:
        event.word=forced;pack=law.events(0)
    finally:event.word=original
    expected=np.arange(event.POSITIVE)%2
    require(np.array_equal(pack['original_edge_index'][:event.POSITIVE],expected),'Half-open positive CDF boundary differs')
    require(np.all(pack['label'][:event.POSITIVE]==1) and np.all(pack['label'][event.POSITIVE:]==0),'Positive/negative label law changed')
    require(np.all(pack['effective_weight']==1),'Original edge weights incorrectly applied twice')
    require(np.all(pack['requested_chart']==-1),'Root events gained chart conditioning')
    require(np.all(pack['a'][event.POSITIVE:]==0) and np.all(pack['b'][event.POSITIVE:]==1),'Uniform nonself rejection changed endpoint pair')
    require(pack['negative_source_neighbor_count']==event.NEGATIVE,'Existing source neighbors were removed or relabeled from negatives')
    require(pack['uniform_word_attempts']==3*event.NEGATIVE,'Self-rejection work was omitted')
    event.validate_pack(law,pack,0,pack['event_sha256'])
    # Entire ordered scientific tape, independently scalar-encoded from IDs.
    payload=b'P2-R2-counter-sha256-v1\0ordered-root-pack-v1\0'+(2026103022).to_bytes(8,'little')+(0).to_bytes(8,'little')
    for key in ('ids_a','ids_b'):
        payload+=b''.join(int(value).to_bytes(8,'little') for value in pack[key])
    # Exact IEEE754 encodings of 0,1,-1 avoid an implementation dtype cast.
    payload+=b'\0\0\x80\x3f'*event.POSITIVE+b'\0\0\0\0'*event.NEGATIVE
    payload+=b'\0\0\x80\x3f'*event.EVENTS+b'\xff\xff\xff\xff'*event.EVENTS
    require(hashlib.sha256(payload).hexdigest()==pack['event_sha256'],'Ordered ID/label/weight/chart tape differs')
    mutable=np.array([17,101,999],np.uint64)
    other=event.RootLaw(mutable,np.array([0,1],np.uint32),np.array([1,2],np.uint32),np.array([1.,3.],np.float32),identity={'copy':True})
    mutable[0]=0;require(other.ids[0]==17,'Caller mutated frozen stable IDs')
    for name in ('ids','a','b','weights','cdf','keys'):
        rejects(lambda name=name:getattr(law,name).setflags(write=True),'law immutable bytes '+name)
    for name in ('a','b','ids_a','ids_b','label','effective_weight','requested_chart','original_edge_index'):
        rejects(lambda name=name:pack[name].setflags(write=True),'event immutable bytes '+name)
    rejects(lambda:pack.__setitem__('update',1),'immutable pack mapping',types=(AttributeError,TypeError))
    return {'positive_cdf_boundary_quarter':True,'original_weight_used_only_for_sampling':True,
            'uniform_nonself_rejection':True,'negative_source_neighbors_retained':event.NEGATIVE,
            'independent_entire_ordered_pack_hash':True,'law_and_event_arrays_immutable':True}


def check_commit_resume():
    law=tiny_law();continuous=event.RootStream(law);tape=bytearray();saved=None;saved_tape=None
    expected_positive=[0,0,0];expected_edges=[0,0];expected_noise=0;expected_attempts=0;expected_tape=bytearray()
    for update in range(4):
        oracle=scalar_pack(update)
        pack=continuous.next();require(continuous.next() is pack,'Uncommitted event was regenerated')
        require(pack['update']==update,'Successful-update counter changed')
        for field,key in [('a','a'),('b','b'),('original_edge_index','edges')]:
            require(pack[field].tolist()==oracle[key],'Independent actual counter law '+field)
        require(pack['ids_a'].tolist()==[(17,101,999)[i] for i in oracle['a']] and pack['ids_b'].tolist()==[(17,101,999)[i] for i in oracle['b']],'Independent actual stable endpoints')
        require(pack['event_sha256']==oracle['digest'] and pack['uniform_word_attempts']==oracle['attempts'] and pack['negative_source_neighbor_count']==oracle['noise'],'Independent scientific hash/diagnostic counts')
        for a,b,e in zip(oracle['a'][:1638],oracle['b'][:1638],oracle['edges'][:1638]):
            expected_positive[a]+=1;expected_positive[b]+=1;expected_edges[e]+=1
        expected_noise+=oracle['noise'];expected_attempts+=oracle['attempts'];expected_tape.extend(bytes.fromhex(oracle['digest']))
        tape.extend(continuous.commit(pack))
        require(continuous.positive_counts.tolist()==expected_positive and continuous.edge_counts.tolist()==expected_edges,'Independent per-ID/per-edge exposure histogram')
        require(continuous.negative_source_neighbor_count==expected_noise and continuous.uniform_word_attempts==expected_attempts,'Independent cumulative negative diagnostics')
        require(bytes(tape)==bytes(expected_tape),'Independent cumulative accepted tape')
        if update==1:saved=continuous.state_dict();saved_tape=bytes(tape)
    final=continuous.state_dict();restored=event.RootStream(law);restored.restore(saved,saved_tape)
    resumed_tape=bytearray(saved_tape)
    for update in range(2,4):resumed_tape.extend(restored.commit(restored.next()))
    same(restored.state_dict(),final,'Exact continuous/resumed committed state')
    require(bytes(resumed_tape)==bytes(tape),'Accepted event tape changed under resume')
    require(int(final['positive_counts'].sum())==4*2*event.POSITIVE and int(final['edge_counts'].sum())==4*event.POSITIVE,'Endpoint/edge exposure differs from work')
    before=restored.positive_counts.copy();export=restored.state_dict();export['positive_counts'][:]=0
    require(np.array_equal(restored.positive_counts,before),'Exported state aliases mutable counters')
    saved_before=saved['positive_counts'].copy();restored.positive_counts[0]+=1
    require(np.array_equal(saved['positive_counts'],saved_before),'Restored counters alias inherited checkpoint')
    # Field-specific tampering: the restore witness does not regenerate the
    # whole historical stream; checkpoint provenance remains a producer duty.
    mutators=[('counter_bool',lambda state:state.update(successful_updates=True)),
              ('counter_float',lambda state:state.update(successful_updates=2.0)),
              ('identity',lambda state:state['identity'].update(fixture='changed')),
              ('bindings',lambda state:state['bindings'].update(ids='0'*64)),
              ('first_hash',lambda state:state.update(first_batch_sha256='0'*64)),
              ('last_hash',lambda state:state.update(last_batch_sha256='0'*64)),
              ('chain',lambda state:state.update(hash_chain='0'*64)),
              ('positive_mass',lambda state:state['positive_counts'].__setitem__(0,state['positive_counts'][0]+1)),
              ('edge_mass',lambda state:state['edge_counts'].__setitem__(0,state['edge_counts'][0]+1)),
              ('negative_noise',lambda state:state.update(negative_source_neighbor_count=2*event.NEGATIVE+1)),
              ('rejection_work',lambda state:state.update(uniform_word_attempts=0))]
    rejected=[]
    for name,change in mutators:
        state=copy.deepcopy(saved);change(state);candidate=event.RootStream(law)
        rejects(lambda:candidate.restore(state,saved_tape),'malformed restored '+name)
        require(candidate.failed,'Failed restore remained reusable: '+name)
        rejects(candidate.next,'poisoned restored stream '+name);rejected.append(name)
    for corrupt in (saved_tape[:-1],bytes([saved_tape[0]^1])+saved_tape[1:]):
        candidate=event.RootStream(law);rejects(lambda:candidate.restore(saved,corrupt),'truncated/changed committed tape')
        require(candidate.failed,'Corrupt tape restore remained reusable')
    # Failure after the running tape/chain changed must poison all later use.
    partial=event.RootStream(law);pack=partial.next();partial.positive_counts=np.zeros(0,np.uint64)
    rejects(lambda:partial.commit(pack),'partial counter commit')
    require(partial.failed and partial.tape_hash.hexdigest()!=hashlib.sha256().hexdigest(),'Injected failure did not cover partially changed tape')
    poisoned_all(partial,pack,saved,saved_tape,'partially committed stream')
    # Allocation failure at the second counter copy must not publish a cursor.
    candidate=event.RootStream(law);original=np.array;calls=[0]
    def fail_second(*args,**kwargs):
        calls[0]+=1
        if calls[0]==2:raise MemoryError('Synthetic second restore allocation')
        return original(*args,**kwargs)
    try:
        np.array=fail_second;rejects(lambda:candidate.restore(saved,saved_tape),'second allocation restoration')
    finally:np.array=original
    require(calls[0]==2 and candidate.failed and candidate.successful_updates==0,'Failed allocating restore partially published state')
    poisoned_all(candidate,pack,saved,saved_tape,'second allocation failed restoration')
    return {'continuous_updates':4,'resumed_prefix_updates':2,'resumed_suffix_updates':2,
            'exact_state_tape_and_exposure_parity':True,'independent_scalar_counter_and_per_ID_edge_histograms':True,'rejected_restore_fields':rejected,
            'changed_and_truncated_tape_rejected':True,'partial_commit_poisoned':True,
            'second_restore_allocation_poisoned_without_publication':True,
            'limitation':'Sums/hashes authenticate committed state, not arbitrary forged historical counter distributions; exact producer provenance is still required.'}


def check_payload_integrity():
    law=tiny_law();stream=event.RootStream(law);original=stream.next()
    cases=[('update',lambda pack:pack.update(update=1)),
           ('endpoints',lambda pack:pack['a'].__setitem__(0,3)),
           ('stable_ids',lambda pack:pack['ids_a'].__setitem__(0,18)),
           ('labels',lambda pack:pack['label'].__setitem__(0,0)),
           ('effective_weight',lambda pack:pack['effective_weight'].__setitem__(0,3)),
           ('chart',lambda pack:pack['requested_chart'].__setitem__(0,0)),
           ('positive_edge',lambda pack:pack['original_edge_index'].__setitem__(0,1-int(pack['original_edge_index'][0]))),
           ('negative_edge',lambda pack:pack['original_edge_index'].__setitem__(1638,0)),
           ('digest',lambda pack:pack.update(event_sha256='0'*64)),
           ('noise',lambda pack:pack.update(negative_source_neighbor_count=pack['negative_source_neighbor_count']+1)),
           ('attempt_floor',lambda pack:pack.update(uniform_word_attempts=0)),
           ('dtype',lambda pack:pack.update(label=pack['label'].astype(np.float64))),
           ('shape',lambda pack:pack.update(b=pack['b'][:-1]))]
    rejected=[]
    for name,change in cases:
        altered={key:(value.copy() if isinstance(value,np.ndarray) else value) for key,value in original.items()}
        change(altered)
        rejects(lambda:event.validate_pack(law,altered,0,original['event_sha256']),'changed actual event '+name)
        rejected.append(name)
    # The validation floor alone cannot authenticate an arbitrary larger
    # rejection count. The stream's separate generated-metadata binding must.
    altered=dict(original);altered['uniform_word_attempts']+=1
    event.validate_pack(law,altered,0,original['event_sha256'])
    stream.pending=altered
    rejects(lambda:stream.commit(altered),'changed diagnostic count at exact pending commit')
    require(stream.successful_updates==0 and stream.tape_hash.hexdigest()==hashlib.sha256().hexdigest(),'Invalid commit advanced accepted work')
    clean=event.RootStream(law);state=clean.state_dict()
    poisoned_all(stream,altered,state,b'','changed pending diagnostic')
    return {'rejected_payload_fields':rejected,'commit_generated_metadata_binding':True,
            'all_four_poison_entrypoints_checked':True,'successful_updates_from_invalid_commits':0}


def qualify():
    return {'status':'passed','hash_encoding':check_hash_encoding(),
            'scientific_law':check_original_weight_law(),'committed_state':check_commit_resume(),
            'payload_integrity':check_payload_integrity(),
            'scope':'Synthetic root event law only; no corpus graph binding, model/Adam paired transaction, actual source serving or complete cost qualification.'}
