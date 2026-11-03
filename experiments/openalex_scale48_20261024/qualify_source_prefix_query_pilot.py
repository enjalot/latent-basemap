"""R62 literal geometry, parent replays and complete synthetic publication."""
from .common import *
from . import source_prefix_query_pilot as e
from . import source_prefix_query_core as core
from .source_prefix_query_checks import core_oracles
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from types import SimpleNamespace
import multiprocessing as mp
import tempfile
import time
import numpy as np


class SerialPool:
    def __init__(self,*args,initializer=None,initargs=(),**kwargs):
        if initializer:initializer(*initargs)
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def imap_unordered(self,fn,values,**kwargs):return map(fn,values)


def synthetic_publication(folder):
    rng=np.random.default_rng(62027);n=256;nq=16;width=64
    lo=np.array([[0.,0.],[.5,0.],[0.,.5],[.5,.5]]);hi=lo+.5
    refs=np.vstack([rng.uniform(a+.015,b-.015,(width,2)) for a,b in zip(lo,hi)]);refs[20:25]=refs[20]
    owners=np.repeat(np.arange(4),width);qo=np.arange(nq)%4;ri=rng.permutation(n).astype(np.int64)+100
    qi=np.arange(9000,9000+nq,dtype=np.int64);qi[0]=ri[0]
    positives=np.array([refs[owner*width+30:owner*width+45] for owner in qo]);initial=positives[:,0].copy()
    search_lo=lo[qo]+.001;search_hi=hi[qo]-.001;radii=np.full(nq,.04);rows=np.array([0,1,3,4,7,9,12,15],np.int64)
    tasks=[];parents={};parent_fields=e.shards.empty_fields(nq)['halving8to4']
    for owner in range(4):
        chosen=np.flatnonzero(qo==owner)
        task=(chosen,refs[owner*width:(owner+1)*width],positives[chosen],initial[chosen],radii[chosen],search_lo[chosen],search_hi[chosen],lo[qo[chosen]],hi[qo[chosen]])
        for i,row in enumerate(chosen):
            p=core.parent.optimize(task[1],task[2][i],task[3][i],task[4][i],task[5][i],task[6][i],'halving8to4');parents[int(row)]=p
            k=len(p['seed_indices']);parent_fields['coordinates'][row]=p['coordinates'];parent_fields['proxy'][row]=p['proxy']
            for a,b in [('sweeps','sweeps'),('winner','winning_start')]:parent_fields[b][row]=p[a]
            for a,b in [('proposals','proposals'),('seed_indices','seeds'),('first_scores','first_scores')]:parent_fields[b][row,:k]=p[a]
            parent_fields['survivors'][row,:len(p['survivors'])]=p['survivors']
        take=np.flatnonzero(np.isin(chosen,rows));tasks.append((chosen[take],task[1],*[v[take] for v in task[2:]]))
    parent_fields['proxy']=np.c_[np.zeros(nq),parent_fields['proxy']]
    saved=e.save_arrays(folder/'input',dict(refs=refs,ids=np.r_[ri,qi],owner=np.r_[owners,qo],lower=lo,upper=hi,groups=np.arange(nq)//2,
        order=np.arange(n),starts=np.arange(0,n+1,width)))
    inp={k:saved[v] for k,v in [('reference_coordinates','refs'),('ids','ids'),('owner','owner'),('lower','lower'),('upper','upper')]}
    identity=dict(dataset='synthetic',dimension=2,fitted_reference_count=n,source_support_rows=2000000)
    truth_path=folder/'truth/manifest.json';immutable(truth_path,dict(status='synthetic'));identity['truth']=bind(truth_path)
    counts=15+np.arange(nq)%3;offsets=np.r_[0,np.cumsum(counts)].astype(np.int64)
    tpos=np.concatenate([np.arange(20,20+c) for c in counts]);tids=ri[tpos]
    weights=np.concatenate([np.r_[np.ones(14),np.full(c-14,1/(c-14))] for c in counts])
    truth=dict(offsets=offsets,ids=tids,weights=weights,query_ids_sha256=e.array_sha256(qi),reference_ids_set_sha256=e.array_sha256(np.sort(ri)))
    controls={};views={};queries=parent_fields['coordinates'];policy=dict(kind='distance',placements=['single'])
    for view in e.VIEWS:
        mask=np.zeros((nq,4),bool);mask[np.arange(nq),qo]=True
        if view=='calibrated_window':mask[np.arange(nq),(qo+1)%4]=True
        if view=='global':mask[:]=True
        results=[]
        for row in range(nq):
            positions=np.flatnonzero(mask[row,owners]);a,b=offsets[row:row+2]
            results.append(e.exact.original.core.old.score_view(policy,queries[row:row+1],refs[positions],positions,ri,tpos[a:b],weights[a:b],int(qi[row])))
        arrays=e.pack(results,offsets,tids,weights);arrays={e.exact.original.core.TOP_FIELDS.get(k,k):v for k,v in arrays.items()}
        path=folder/'controls'/view/'summary.json';immutable(path,dict(identity=identity,arrays=e.save_arrays(path.parent,arrays)));controls[view]=bind(path)
        if view!='global':views[view]=dict(index=dict(reference_owner_order=saved['order'],reference_owner_offsets=saved['starts']),arm=e.save_arrays(folder/'masks'/view,dict(loaded_leaves=mask)))
    search=dict(arrays=dict(halving8to4=e.save_arrays(folder/'parent-search',parent_fields)))
    x=dict(inputs=inp,identity=identity,controls=controls,search=search,role='synthetic',count=n,support=2,views=views,
        reference_metric_bindings={},query_families=saved['groups'])
    reg=folder/'registration.json';intent=folder/'intent.json';place=folder/'placements.json';scores=folder/'scores.json';gate=folder/'gate.json'
    immutable(reg,dict(context=x,source_inputs=[]));immutable(intent,dict(pilot=dict(rows=rows.tolist())))
    common=dict(validate=lambda:None,REG=reg,INTENT=intent,BASE=folder,PLACE=place,SCORES=scores,GATE=gate,
        mp=SimpleNamespace(get_context=lambda mode:SimpleNamespace(Pool=SerialPool)))
    injected(e.place,**common,context=lambda:x,source_inputs=lambda rr:dict(tasks=tasks,inputs=[]))()
    receipt=read(place);assert receipt['all_points_stay_in_original_owner'] and receipt['all_parent_queries_replayed_exactly']
    # Source prefixes preserve the original parent trajectory and owner containment.
    sample=tasks[0];one=(sample[0][:1],sample[1],*[v[:1] for v in sample[2:]])
    forward=e.source_task(one)
    with mp.get_context('spawn').Pool(2,initializer=e.parent.single_thread) as pool:spawned=pool.map(e.source_task,[one])[0]
    e.source_equal(forward[0][1],spawned[0][1])
    expected=core.prefix_agreements(one[1],one[2][0],forward[0][1]['bank'])
    np.testing.assert_array_equal(forward[0][1]['prefixes'],expected)
    injected(e.score,**common,_load_truth_panel=lambda p:({},truth))()
    index=read(scores);comparisons=0
    for view,arms in index['scores'].items():
        for arm,b in arms.items():
            summary=read(b['path']);a={k:e.inputs.array(v) for k,v in summary['arrays'].items()}
            assert summary['query_count']==len(rows) and summary['reference_count']==n
            assert not summary['global_map_or_canonical_score'] and summary['identity']['full_query_population_identity']==identity
            assert Path(b['path']).is_relative_to(folder/'scores'/view/arm)
            np.testing.assert_array_equal(a['truth_offsets'],np.r_[0,np.cumsum(counts[rows])])
            assert e.inverse_core.inverse(a)['budgets'].shape==(len(rows),4)
            q=e.inputs.array(receipt['placements'][arm])
            for slot,row in enumerate(rows):
                if view=='global':positions=np.arange(n)
                else:positions=np.flatnonzero(e.inputs.array(views[view]['arm']['loaded_leaves'])[row,owners])
                begin,end=offsets[row:row+2];expected=e.exact.original.core.old.score_view(policy,q[slot:slot+1],refs[positions],positions,ri,tpos[begin:end],weights[begin:end],int(qi[row]))
                for key,value in expected.items():
                    if key in ['rank_strictly_closer','rank_tie_count']:
                        left,right=a['truth_offsets'][slot:slot+2];got=a[key][left:right]
                    else:got=a[key][slot]
                    np.testing.assert_array_equal(got,value);comparisons+=1
    injected(e.readout,**common)();out=read(gate)
    assert out['full_initial_replication_admitted']==e.should_expand(out['records']) and out['full_initial_requires_separately_qualified_producer']
    return dict(full_search_score_gate_publication=True,all_three_views_all_four_arms_checked=True,ragged_subset_score_array_comparisons=comparisons,
        owner_containment_and_source_prefixes_verified=True,spawned_query_replay=True,full_denominator_self_exclusion_fractional_ties_and_zero_coverage_checked=True)


def source_order_witnesses(source,rows):
    from . import reference_core
    fit=source['fit'];registration=read(fit['registration']['path']);graph=read(registration['graph']['path'])
    n=source['c']['count'];anchors=e.inputs.array(fit['query_source15']);owner=e.inputs.array(source['p']['owner'])[n:]
    bindings=[bind(reference_core.__file__),fit['registration'],registration['graph']];checked=0
    for cell in np.unique(owner[rows]):
        b=next(v for v in graph['files'] if int(Path(v['path']).stem.removeprefix('leaf'))==cell);assert bind(b['path'])==b
        with np.load(b['path']) as arrays:qrows,qanchors=reference_core.query_anchors(arrays['rows'],arrays['indices'],n)
        for row in rows[owner[rows]==cell]:
            index=int(np.flatnonzero(qrows==n+row)[0]);np.testing.assert_array_equal(qanchors[index],anchors[row]);checked+=1
        bindings.append(b)
    assert checked==len(rows)
    return dict(original_ranked_graph_query_anchor_replays=checked,original_order_retained_without_source_resorting=True,bindings=bindings)


def run():
    e.parent.single_thread();start=time.monotonic();e.parent.validate();e.windows.validate();e.exact.validate()
    assert not e.QUAL.exists() and not e.REG.exists() and not e.BASE.exists()
    intent=read(e.INTENT);assert intent['policies']==core.POLICIES and intent['gates']==e.GATES
    independent=core_oracles()
    with tempfile.TemporaryDirectory(prefix='r62-qualification-',dir=ROOT/'data') as temp:synthetic=synthetic_publication(Path(temp))
    x=e.context();rows=np.asarray(intent['pilot']['rows'],np.int64);source=e.source_inputs(rows)
    old={k:e.inputs.array(b) for k,b in x['search']['arrays']['halving8to4'].items()};actual=0
    for row in rows[np.linspace(0,len(rows)-1,8,dtype=int)]:
        task=next(a for a in source['tasks'] if row in a[0]);i=int(np.flatnonzero(task[0]==row)[0])
        parent=core.parent.optimize(task[1],task[2][i],task[3][i],task[4][i],task[5][i],task[6][i],'halving8to4')
        e.replay_helpers.control_check(parent,old,int(row));actual+=1
        assert (task[5][i]>=task[7][i]).all() and (task[6][i]<task[8][i]).all()
    anchor_evidence=source_order_witnesses(source,rows[np.linspace(0,len(rows)-1,8,dtype=int)])
    known=rows[np.linspace(0,len(rows)-1,8,dtype=int)];tp=x['identity']['truth'];meta,ta=e._load_truth_panel(Path(tp['path']).parent)
    ids=e.inputs.array(x['inputs']['ids']);n=x['count'];offsets,tids,weights=e.metrics._validate_truth({**meta,**ta},ids[n:],ids[:n]);off,ti,tw=e.subset_truth(offsets,tids,weights,known)
    order=np.argsort(ids[:n],kind='stable');positions=order[np.searchsorted(ids[:n][order],ti)]
    with tempfile.TemporaryDirectory(prefix='r62-parent-witness-',dir=ROOT/'data') as temp:
        folder=Path(temp);a=e.save_arrays(folder,dict(rows=known,queries=old['coordinates'][known]));config=dict(context=x,arrays=dict(rows=a['rows']),placements={arm:a['queries'] for arm in e.ARMS})
        e.score_init(config,positions,off,tw);got=e.score_rows(range(len(known)));checks=0
        for view in e.VIEWS:
            expected=e.control_arrays(read(x['controls'][view]['path']),known)
            for arm in e.ARMS:
                data=e.pack([v[view][arm] for _,v in got],off,ti,tw)
                for key,value in expected.items():np.testing.assert_array_equal(data[key],value);checks+=1
    pair=dict(mean=[.001]+[0.]*5,ci95=[[.0001]+[-.002]*5,[.01]*6]);pairs={view:json.loads(json.dumps(pair)) for view in e.VIEWS}
    assert all(e.checks(pairs,1.2,True).values());boundary=0
    for view in e.VIEWS:
        for j in range(6):
            changed=json.loads(json.dumps(pairs));changed[view]['ci95'][0][j]=0. if view=='global' and j==0 else -.002001
            assert not all(e.checks(changed,1.2,True).values());boundary+=1
    bad=json.loads(json.dumps(pairs));bad['global']['mean'][0]=np.nextafter(.001,0.)
    assert not all(e.checks(bad,1.2,True).values()) and not all(e.checks(pairs,np.nextafter(1.2,2.),True).values()) and not all(e.checks(pairs,1.2,False).values())
    for p in core.POLICIES:
        assert e.should_expand([dict(arm=p['arm'],gate_passed=True,can_authorize_full_initial=p['eligible'])])==p['eligible']
        assert not e.should_expand([dict(arm=p['arm'],gate_passed=False,can_authorize_full_initial=p['eligible'])])
    jobs=[];writes=[]
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(spec)
    injected(e.admit,validate=lambda:None,context=lambda:x,read=lambda p:dict(initial_context=x,initial_source_inputs=source['inputs']) if Path(p)==e.QUAL else read(p),
        bind=lambda p:dict(path=str(p),sha256='fixture') if Path(p)==e.QUAL else bind(p),immutable=lambda p,v:writes.append((p,v)),job=capture)()
    assert len(jobs)==4 and len(writes)==1 and len({j['expected_outputs'][0] for j in jobs})==4
    immutable(e.QUAL,dict(status='passed',source=bind(__file__),producer=bind(e.__file__),core=bind(core.__file__),intent=bind(e.INTENT),
        bound_sources=[bind(p) for p in e.numerical_sources()]+anchor_evidence['bindings'],source_anchor_order=anchor_evidence,initial_context=x,initial_source_inputs=source['inputs'],independent=independent,synthetic=synthetic,
        actual_parent_search_replays=actual,actual_parent_queries_scored=len(known),actual_parent_array_comparisons=checks,gate_boundary_checks=boundary+3,
        eligible_and_diagnostic_conditional_dispatch_checked=True,virtual_bounded_jobs=len(jobs),no_new_actual_prefix_or_candidate_outcomes_opened=True,no_queue_written=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R62 pilot qualified',checks,'actual parent array comparisons',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
