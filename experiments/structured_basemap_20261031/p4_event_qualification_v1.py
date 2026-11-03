"""UNADMITTED P4 event qualification source; synthetic only and no CLI.

Run under an admitted numerical stage, not while controls remain open. These
checks do not authenticate a real source graph or measure complete-card cost.
"""
from __future__ import annotations

import copy
import torch

from . import p4_events_v1 as events


def require(condition,message):
    if not bool(condition):raise AssertionError(message)


def fails(function,label):
    try:function()
    except (ValueError,RuntimeError):return label
    raise AssertionError('P4 event failure was accepted: '+label)


def scalar_word(update,index,kind,retry,stage):
    """Separate Python unsigned-integer Philox reference, not tensor helper."""
    mask=(1<<32)-1;c=[update,index,kind,retry];k=[20261030,stage]
    for _ in range(10):
        a=0xD2511F53*c[0];b=0xCD9E8D57*c[2]
        c=[((b>>32)^c[1]^k[0])&mask,b&mask,((a>>32)^c[3]^k[1])&mask,a&mask]
        k=[(k[0]+0x9E3779B9)&mask,(k[1]+0xBB67AE85)&mask]
    return c[0]


def scalar_uniform(bound,update,index,kind,stage):
    limit=(1<<32)-((1<<32)%bound)
    for retry in range(10000):
        word=scalar_word(update,index,kind,retry,stage)
        if word<limit:return word%bound,retry+1
    raise AssertionError('Scalar fixture exhausted rejection guard')


def graph(device,stage='residual',*,heterogeneous=False):
    rows=([[] if i in (7,36) else sorted({(i+j)%37 for j in range(1,2+i%5)}) for i in range(37)]
        if heterogeneous else [sorted({(i+1)%36,(i+2)%36,(i+35)%36}) for i in range(36)]+[[]])
    offsets=[0]
    for row in rows:offsets.append(offsets[-1]+len(row))
    left=torch.tensor(offsets,dtype=torch.int64,device=device)
    target=torch.tensor([v for row in rows for v in row],dtype=torch.int64,device=device)
    ids=1000+17*torch.arange(37,dtype=torch.int64,device=device)
    return events.Events(left,target,ids,stage=stage,identity={'fixture':'ordered-37-with-zero-degree-v1'}),rows


def expected_anchors(count,stage,positive_rows=None):
    positive_rows=list(range(36)) if positive_rows is None else positive_rows
    generator=torch.Generator(device='cpu').manual_seed(20261030+events.POLICY['stage_ids'][stage]);result=[]
    while len(result)<count:result.extend(positive_rows[i] for i in torch.randperm(len(positive_rows),generator=generator).tolist())
    return result[:count]


def check_exact_stream(device,*,heterogeneous=False):
    stream,rows=graph(device,heterogeneous=heterogeneous);pack=stream.next();left=pack.left.cpu().tolist();right=pack.right.cpu().tolist()
    positive_rows=[i for i,row in enumerate(rows) if row];zero_rows=[i for i,row in enumerate(rows) if not row]
    anchors=expected_anchors(1638,'residual',positive_rows);require(left[:1638]==anchors,'Not complete seeded anchor cycles')
    expected_positive=[];expected_negative=[]
    for i,a in enumerate(anchors):
        draw,_=scalar_uniform(len(rows[a]),0,i,0,1);expected_positive.append(rows[a][draw])
    for i in range(14746):
        a=anchors[i%1638];draw,_=scalar_uniform(36,0,i,1,1);expected_negative.append(draw+(draw>=a))
    require(right==expected_positive+expected_negative,'Actual uniform P4 endpoints differ from scalar Philox law')
    require(left[1638:]==[anchors[i%1638] for i in range(14746)],'Negative anchors were not cyclic positive reuse')
    require(torch.equal(pack.labels,torch.tensor([1.]*1638+[0.]*14746,device=device)),'Binary events or multiplicities changed')
    expected_direct=[b in rows[a] for a,b in zip(left[1638:],right[1638:])]
    expected_reverse=[a in rows[b] for a,b in zip(left[1638:],right[1638:])]
    require(pack.negative_directed_conflict.cpu().tolist()==expected_direct,'Directed conflict count wrong')
    require(pack.negative_reverse_conflict.cpu().tolist()==expected_reverse,'Reverse conflict count wrong')
    require(sum(expected_direct)>0 and sum(expected_reverse)>0,'Neighbor negatives were silently excluded')
    require(all(a!=b for a,b in zip(left,right)),'Identical canonical ID leaked')
    require(all(i in right[1638:] and i not in left[:1638] for i in zero_rows),'Zero-degree row excluded from negatives or included as positive anchor')
    offsets=[0]
    for row in rows:offsets.append(offsets[-1]+len(row))
    expected_edge=[offsets[a]+rows[a].index(b) for a,b in zip(anchors,expected_positive)]
    require(pack.positive_edge_rows.cpu().tolist()==expected_edge,'Actual per-row CSR edge offsets differ from independent oracle')
    digest=pack.digest(stream.ids);require(stream.commit()==digest,'Accepted event digest changed')
    state=stream.state_dict();require(int(state['anchor_counts'].sum())==1638 and int(state['edge_counts'].sum())==1638,'Committed positive exposure wrong')
    require(int(state['positive_endpoint_counts'].sum())==3276 and int(state['negative_endpoint_counts'].sum())==29492,'Endpoint multiplicity lost')
    require(int(stream.anchor_counts[positive_rows].max()-stream.anchor_counts[positive_rows].min())<=1,'Incomplete unbiased anchor cycle')
    def histogram(values,size):
        counts=[0]*size
        for value in values:counts[value]+=1
        return counts
    negative_left=[anchors[i%1638] for i in range(14746)]
    for field,expected in [('anchor_counts',histogram(anchors,37)),
            ('positive_endpoint_counts',histogram(anchors+expected_positive,37)),
            ('negative_endpoint_counts',histogram(negative_left+expected_negative,37)),
            ('edge_counts',histogram(expected_edge,offsets[-1]))]:
        require(getattr(stream,field).cpu().tolist()==expected,'Independent per-row/per-edge exposure differs: '+field)
    require(stream.directed_conflicts==sum(expected_direct) and stream.union_conflicts==sum(a or b for a,b in zip(expected_direct,expected_reverse)),'False-negative union wrong')
    return dict(accepted_digest=digest,events=16384,zero_degree_rows=len(zero_rows),
        heterogeneous_degrees=heterogeneous,independent_exposure_histograms=True,actual_neighbor_negatives=stream.union_conflicts)


def check_integer_rejections(device):
    bounds=torch.tensor([1,3,17,(1<<31)+1,(1<<32)-1,1<<32]*8,device=device,dtype=torch.int64)
    for stage in (0,1):
        actual,attempts=events.variable_uniform(bounds,137,stage,1)
        expected=[scalar_uniform(int(b),137,i,1,stage) for i,b in enumerate(bounds.cpu())]
        require(actual.cpu().tolist()==[v[0] for v in expected] and attempts.cpu().tolist()==[v[1] for v in expected],'Variable rejection differs from scalar reference')
        require(max(attempts.cpu().tolist())>1,'Rejection adversary never rejected')
    # Force equality with the strict cutoff, then a legal word. A <= bug
    # produces a different attempt count and is detected independently.
    original=events.philox4x32
    def boundary_words(counter,key):
        result=torch.zeros_like(counter);result[:,0]=torch.where(counter[:,3]==0,torch.tensor((1<<32)-1,device=device),torch.tensor(2,device=device));return result
    try:
        events.philox4x32=boundary_words
        value,attempts=events.variable_uniform(torch.tensor([3],device=device),0,0,0,maximum_attempts=2)
        require(value.tolist()==[2] and attempts.tolist()==[2],'Equality at uint32 rejection boundary accepted')
        fails(lambda:events.variable_uniform(torch.tensor([3],device=device),0,0,0,maximum_attempts=1),'bounded-integer-exhaustion')
    finally:events.philox4x32=original
    return dict(scalar_variable_bounds=True,strict_boundary_rejection=True)


def check_resume_and_stage(device):
    initial,_=graph(device);initial.next();initial.commit();saved=copy.deepcopy(initial.state_dict())
    expected=initial.next().digest(initial.ids)
    resumed,_=graph(device);resumed.load_state_dict(saved);actual=resumed.next().digest(resumed.ids)
    require(actual==expected,'Resume changed actual next ordered events across anchor-cycle boundary')
    initial.commit();resumed.commit();require(initial.hash_chain==resumed.hash_chain,'Resumed accepted chain differs')
    for key in ('anchor_counts','positive_endpoint_counts','negative_endpoint_counts','edge_counts'):
        require(torch.equal(getattr(initial,key),getattr(resumed,key)),'Resume changed exposure '+key)
    warm,_=graph(device,'warm');residual,_=graph(device,'residual')
    wp=warm.next();rp=residual.next()
    require(not torch.equal(wp.left,rp.left) and not torch.equal(wp.right,rp.right),
        'Actual warm/residual endpoint streams alias; a stage label in a digest is insufficient')
    for stream,pack in ((warm,wp),(residual,rp)):
        for i in range(64):
            draw,_=scalar_uniform(36,0,i,1,stream.stage_id);a=int(pack.left[1638+i])
            require(int(pack.right[1638+i])==draw+(draw>=a),'Actual negative endpoint does not use declared stage key')
    a,_=graph(device,'warm');b,_=graph(device,'warm')
    require(a.next().digest(a.ids)==b.next().digest(b.ids),'Shape-specific warm producers cannot replay same events')
    bad=copy.deepcopy(saved);bad['anchor_counts'][0]+=1
    target,_=graph(device);fails(lambda:target.load_state_dict(bad),'resume-exposure')
    fails(target.next,'run-after-malformed-restore');fails(target.state_dict,'checkpoint-after-malformed-restore')
    bad=copy.deepcopy(saved);bad['permutation'][1]=bad['permutation'][0]
    target,_=graph(device);fails(lambda:target.load_state_dict(bad),'resume-permutation')
    for field in ('position','cycles_started','total_pair_events'):
        for value in (float(saved[field]),True,-1):
            bad=copy.deepcopy(saved);bad[field]=value;target,_=graph(device)
            fails(lambda:target.load_state_dict(bad),'noninteger-or-negative-'+field)
            fails(target.next,'run-after-counter-restore-failure')
    return dict(exact_checkpoint_next_events=True,exposure_chain=True,independent_stage_keys=True)


def check_failed_transactions(device):
    stream,_=graph(device);pack=stream.next()
    fails(stream.next,'replace-pending');fails(stream.state_dict,'checkpoint-pending')
    pack.right[0]=pack.left[0]
    fails(stream.commit,'mutated-event');require(stream.successful_updates==0,'Failed event advanced successful cursor')
    failed,_=graph(device);original=events.variable_uniform
    def failure(*args,**kwargs):raise RuntimeError('Injected construction failure after anchor-cycle mutation')
    try:
        events.variable_uniform=failure;fails(failed.next,'construction')
    finally:events.variable_uniform=original
    fails(failed.state_dict,'checkpoint-after-construction-failure');fails(failed.next,'retry-after-failed-construction')
    partial,_=graph(device);partial.next();original_counter=partial.positive_endpoint_counts
    class FailingCounter:
        def index_add_(self,*args,**kwargs):raise RuntimeError('Injected second-counter failure after real anchor updates')
    partial.positive_endpoint_counts=FailingCounter()
    try:fails(partial.commit,'mid-commit-counter-failure')
    finally:partial.positive_endpoint_counts=original_counter
    require(int(partial.anchor_counts.sum())==1638 and int(partial.edge_counts.sum())==0,
        'Fault did not exercise a partially mutated committed-event ledger')
    fails(partial.commit,'retry-partial-commit');fails(partial.next,'next-after-partial-commit');fails(partial.state_dict,'checkpoint-partial-commit')
    mutated,_=graph(device);mutated.targets[0]=0
    fails(mutated.next,'changed-source-CSR')
    for field in ('offsets','targets','ids'):
        source,_=graph(device);getattr(source,field).add_(0)
        fails(source.next,'version-'+field)
    return dict(uncommitted_rejected=True,failed_construction_not_resumable=True,
        partial_commit_token_consumed=True,source_mutation_rejected=True)


def run_fixture_suite(device):
    if torch.get_num_threads()!=1:raise ValueError('One numerical thread required')
    return dict(status='passed',exact_stream=check_exact_stream(device),
        heterogeneous_internal_zero=check_exact_stream(device,heterogeneous=True),integers=check_integer_rejections(device),
        resume=check_resume_and_stage(device),transactions=check_failed_transactions(device),
        scope='Synthetic event arithmetic/replay only. Original graph eligibility, actual1M exposure, serialized model/optimizer resume and complete measured costs remain unqualified.')
