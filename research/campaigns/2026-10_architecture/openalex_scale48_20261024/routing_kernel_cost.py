"""Repeated cached-context and allocation timings with frozen-route replay."""
from .common import *
from . import anchor_quadrant_routing as quadrant
from . import mixed_resolution_routing as mixed
from . import priced_fine_routing as priced
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from .stage_benchmarks import job
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/routing-kernel-cost-intent-v1.json'
REG=ROOT/'registrations/routing-kernel-cost-v1.json'
QUAL=ROOT/'reports/routing-kernel-cost-qualification-v1.json'
BASE=ROOT/'reports/routing-kernel-cost'
SELECTORS=['quadrant050','mixed050','priced_quadrant050','priced_fine050','priced_fine075']


def case(support,count):
    c=priced.case(support,count)
    return dict(c,output=BASE/c['key']/'summary.json',cost_registration=ROOT/'registrations/routing-kernel-cost'/(c['key']+'.json'))


def context(support,count):
    c,reg=priced.validated_case(support,count)
    start=time.perf_counter();cpu=time.process_time()
    _,coarse=priced.coarse_index(c,reg);_,fine=priced.load_index(c,reg)
    q=read(quadrant.case(support,count)['routes']);m=read(mixed.case(support,count)['routes']);p=read(c['routes'])
    assert q['inputs']==m['inputs']==p['inputs']==reg['inputs']
    load=priced.inputs.array
    masks=dict(bulk=load(m['arms']['bulk12_replay']['loaded_leaves']),
        quadrant=load(q['arms']['anchor_quadrant050']['loaded_leaves']),
        mixed=load(m['arms']['mixed050_u256']['loaded_leaves']),
        fine_bulk=load(p['arms']['bulk12_replay']['loaded_leaves']),
        fine_mixed=load(p['arms']['mixed050_replay']['loaded_leaves']))
    expected=dict(quadrant050=masks['quadrant'],mixed050=masks['mixed'],
        **{s:load(p['arms'][s]['loaded_leaves']) for s in SELECTORS[2:]})
    prepared_mixed=mixed.core.prepare(coarse);prepared_coarse=priced.core.prepare(coarse);prepared_fine=priced.core.prepare(fine)
    priced.core.forest_grid(**prepared_fine,scores=np.zeros(len(fine['populations'])),mandatory=0,
        payload_prices=np.array([0.]),request_prices=np.array([0.]))
    identity=read(c['control_score'])['identity']
    bindings=[bind(c[k]) for k in ['routes','gate','source_index','coarse_source_index','registration']]
    bindings.extend([bind(quadrant.case(support,count)['routes']),bind(mixed.case(support,count)['routes'])])
    return dict(c=c,reg=reg,coarse=coarse,fine=fine,masks=masks,expected=expected,
        prepared_mixed=prepared_mixed,prepared_coarse=prepared_coarse,prepared_fine=prepared_fine,
        anchors=load(reg['inputs']['anchors']),training_owner=load(reg['inputs']['training_owner']),
        owners=load(reg['inputs']['owner'])[c['count']:],query_ids=load(reg['inputs']['ids'])[c['count']:],
        identity={k:identity[k] for k in ['query_ids_sha256','reference_ids_set_sha256','source_support_rows']},
        inputs=bindings,preparation_wall_seconds=time.perf_counter()-start,preparation_cpu_seconds=time.process_time()-cpu)


def source_context(x,row,level):
    index=x[level]
    return priced.core.source_context(index,x['anchors'][row],x['training_owner'],index['cell_owner'],index['populations'])


def select(x,row,selector,contexts):
    owner=int(x['owners'][row]);masks=x['masks']
    if selector=='quadrant050':
        p,h,_=contexts['coarse'];f=x['coarse'];scores=.5*p+.5*h
        return quadrant.core.allocate_quadrants(scores,f['populations'],f['cell_owner'],owner,np.flatnonzero(masks['bulk'][row]))
    if selector=='mixed050':
        p,h,_=contexts['coarse'];f=x['coarse'];scores=.5*p+.5*h
        return mixed.core.allocate(x['prepared_mixed'],scores,f['populations'],f['cell_owner'],owner,
            np.flatnonzero(masks['bulk'][row]),np.flatnonzero(masks['quadrant'][row]),256,'mixed')
    assert selector in SELECTORS[2:]
    level='coarse' if selector=='priced_quadrant050' else 'fine';p,h,_=contexts[level];f=x[level]
    alpha=.75 if selector=='priced_fine075' else .5;scores=(1-alpha)*p+alpha*h
    base=masks['bulk' if level=='coarse' else 'fine_bulk'][row]
    incumbent=masks['mixed' if level=='coarse' else 'fine_mixed'][row]
    return priced.core.allocate(x['prepared_'+level],scores,f['populations'],f['cell_owner'],owner,
        np.flatnonzero(base),np.flatnonzero(incumbent))


def verify(x,row,selector,selected):
    if selector=='priced_quadrant050':
        selected=np.flatnonzero(np.isin(x['fine']['cell_parent'],selected))
    np.testing.assert_array_equal(np.sort(selected),np.flatnonzero(x['expected'][selector][row]))


def describe(values):
    values=np.asarray(values,np.float64)
    assert values.ndim==2 and values.shape[0]==3 and values.shape[1]>0 and np.isfinite(values).all() and (values>=0).all()
    levels=[.5,.95,1.]
    return dict(quantile_levels=levels,per_pass_quantiles=[np.quantile(v,levels).tolist() for v in values],
        per_query_median_across_passes_quantiles=np.quantile(np.median(values,axis=0),levels).tolist(),
        per_query_maximum_minus_minimum_quantiles=np.quantile(np.ptp(values,axis=0),levels).tolist())


def validate():
    for e in [quadrant,mixed,priced]:e.validate()
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__) and q['intent']==bind(INTENT)
    for b in q['numerical_sources']:assert bind(b['path'])==b
    assert read(INTENT)['selectors']==SELECTORS
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)


def run(support,count):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);validate();start=time.perf_counter();cpu=time.process_time()
    c=case(support,count);registration=read(c['cost_registration']);x=context(support,count)
    assert registration['inputs']==x['inputs']
    intent=read(INTENT);rows=np.array(intent['sample_rows'],np.int32)
    kernels=np.empty((3,len(rows),len(SELECTORS),2));contexts=np.empty((3,len(rows),2,2));details={}
    for repeat in range(3):
        rng=np.random.default_rng(intent['order_seed']+repeat)
        for index in rng.permutation(len(rows)):
            row=int(rows[index]);source={}
            for level_index in rng.permutation(2):
                level=['coarse','fine'][level_index];t=time.perf_counter();cp=time.process_time()
                source[level]=source_context(x,row,level)
                contexts[repeat,index,level_index]=[time.perf_counter()-t,time.process_time()-cp]
            for selector_index in rng.permutation(len(SELECTORS)):
                selector=SELECTORS[selector_index];t=time.perf_counter();cp=time.process_time()
                selected,work=select(x,row,selector,source)
                kernels[repeat,index,selector_index]=[time.perf_counter()-t,time.process_time()-cp]
                verify(x,row,selector,selected)
            detail={level:source[level][2] for level in ['coarse','fine']}
            if repeat==0:details[row]=detail
            else:assert detail==details[row]
    folder=c['output'].parent;folder.mkdir(parents=True,exist_ok=True);array_path=folder/'timings.npz';assert not array_path.exists()
    np.savez(array_path,rows=rows,query_ids=x['query_ids'][rows],allocation_seconds=kernels,context_seconds=contexts)
    summary=[]
    for index,selector in enumerate(SELECTORS):
        summary.append(dict(kind='allocation',selector=selector,wall=describe(kernels[:,:,index,0]),cpu=describe(kernels[:,:,index,1])))
    for index,level in enumerate(['coarse','fine']):
        summary.append(dict(kind='source_context',selector=level,wall=describe(contexts[:,:,index,0]),cpu=describe(contexts[:,:,index,1])))
    immutable(c['output'],dict(status='complete',registration=bind(c['cost_registration']),protocol=bind(REG),
        source=bind(__file__),inputs=x['inputs'],identity=x['identity'],key=c['key'],support_rows=c['support']*1000000,
        reference_rows=c['count'],sample_queries=len(rows),passes=3,allocation_replays=3*len(rows)*len(SELECTORS),
        all_selected_unions_equal_frozen_production=True,arrays=bind(array_path),summary=summary,context_details=details,
        preparation_wall_seconds=x['preparation_wall_seconds'],preparation_cpu_seconds=x['preparation_cpu_seconds'],
        clocks=['perf_counter','process_time'],clock_axis=['wall','cpu'],selectors=SELECTORS,context_levels=['coarse','fine'],
        timing_scope=intent['scope'],limitations=[intent['clocks'],intent['statistics']],
        no_primary_score_or_gate_change=True,total_wall_seconds=time.perf_counter()-start,total_cpu_seconds=time.process_time()-cpu,completed_utc=now()))
    print('Routing kernels replayed and timed',c['key'],3*len(rows)*len(SELECTORS),'allocations',flush=True)


def stage_cell(support,count):
    validate();c=case(support,count)
    if c['cost_registration'].exists():return
    x=context(support,count)
    immutable(c['cost_registration'],dict(status='registered',protocol=bind(REG),inputs=x['inputs'],source=bind(__file__),registered_utc=now()))
    job('routing-kernel-cost-'+c['key'],[PYTHON,'-m',MODULE+'.routing_kernel_cost','run',support,count],
        seconds=600,threads=4,memory=6,disk=.04,outputs=[c['output']],
        dependencies=[REG,QUAL,c['cost_registration'],c['gate'],c['routes'],c['source_index'],c['coarse_source_index']],priority=96)


def stage():
    validate()
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),registered_utc=read(QUAL)['completed_utc']))
    count=0
    for support,refs in priced.CASES:
        if case(support,refs)['gate'].exists():stage_cell(support,refs);count+=1
    print('Kernel cost cells staged',count,flush=True)


def qualify():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    for e in [quadrant,mixed,priced]:e.validate()
    intent=read(INTENT);assert intent['selectors']==SELECTORS and intent['repeats']==3
    rows=np.sort(np.random.default_rng(20261024).choice(4096,512,replace=False))
    np.testing.assert_array_equal(rows,intent['sample_rows']);assert len(np.unique(rows))==512
    summary=describe([[1.,10.],[2.,11.],[3.,90.]])
    np.testing.assert_allclose(summary['per_query_median_across_passes_quantiles'],[6.5,10.55,11.],rtol=0,atol=2e-15)
    np.testing.assert_allclose(summary['per_query_maximum_minus_minimum_quantiles'],[41.,76.1,80.],rtol=0,atol=2e-14)
    for bad in [np.ones((2,10)),np.full((3,10),np.nan),-np.ones((3,10))]:
        try:describe(bad)
        except AssertionError:pass
        else:raise AssertionError('invalid timing summary accepted')
    x=context(*priced.CASES[0]);replays=0
    for row in [0,2048,4095]:
        source={level:source_context(x,row,level) for level in ['coarse','fine']}
        for selector in SELECTORS:
            selected,_=select(x,row,selector,source);verify(x,row,selector,selected);replays+=1
    captured=[];stored={}
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));captured.append(spec)
    def virtual_case(support,count):
        c=case(support,count);return dict(c,cost_registration=ROOT/'qualification-virtual-kernel-cost'/(c['key']+'.json'))
    fn=injected(stage_cell,validate=lambda:None,case=virtual_case,context=lambda s,n:dict(inputs=[]),
        immutable=lambda p,v:stored.setdefault(str(p),v),bind=lambda p:dict(path=str(p),sha256='fixture'),job=capture)
    for support,refs in priced.CASES:fn(support,refs)
    assert len(captured)==len(stored)==4 and len({s['id'] for s in captured})==4
    immutable(QUAL,dict(status='passed',source=bind(__file__),intent=bind(INTENT),
        numerical_sources=[bind(e.__file__) for e in [quadrant,quadrant.core,mixed,mixed.core,priced,priced.core]],
        actual_fixed_witness_allocation_replays=replays,initial_inputs=x['inputs'],
        fixed_sample_identity_verified=True,independent_repeated_measurement_summary_verified=True,
        invalid_summary_fixtures_rejected=3,virtual_jobs=4,no_actual_timing_samples_published=True,
        no_real_queue_written=True,no_primary_score_or_gate_change=True,completed_utc=now()))
    print('Kernel-cost audit qualified:',replays,'actual witness replays and four virtual jobs.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
