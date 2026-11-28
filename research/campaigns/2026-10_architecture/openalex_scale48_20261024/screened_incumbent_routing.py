"""R45: paired cached-pipeline replay, timing and conditional matched-scale admission."""
from .common import *
from . import screened_incumbent_routing_core as core
from . import routing_kernel_cost as inherited
from . import priced_fine_routing as parent
from .stage_benchmarks import job
import numpy as np
import time
import sys

INTENT=ROOT/'registrations/round45-screened-incumbent-routing-intent-v1.json'
MASTER=ROOT/'registrations/round45-screened-incumbent-routing-v1.json'
QUAL=ROOT/'reports/screened-incumbent-routing-qualification-v1.json'
BASE=ROOT/'reports/screened-incumbent-routing'
CASES=parent.CASES
ALGORITHMS=['full_incumbent_pipeline','screened_incumbent_pipeline']
BRANCHES=['mandatory_only','certified_screen','fallback']
GATES=dict(all4096_full_outputs_identical=True,maximum_total_cpu_ratio=.8,
    maximum_each_pass_total_cpu_ratio=.9,maximum_p95_query_median_cpu_ratio=1.10)


def case(support,count):
    c=parent.case(support,count)
    return dict(c,cost_registration=ROOT/'registrations/screened-incumbent-routing'/(c['key']+'.json'),
        output=BASE/c['key']/'summary.json')


def context(support,count):
    start=time.perf_counter();cpu=time.process_time();old=inherited.context(support,count)
    keys=['c','coarse','fine','prepared_mixed','prepared_fine','anchors','training_owner','owners']
    x={k:old[k] for k in keys}
    x['original_populations']=np.bincount(x['coarse']['cell_owner'],weights=x['coarse']['populations']).astype(np.int64)
    route=read(old['c']['routes']);bindings=route['arms']['priced_fine075']
    expected={k:parent.inputs.array(b) for k,b in bindings.items()}
    return dict(algorithm_inputs=x,expected=expected,inputs=old['inputs'],identity=old['identity'],
        query_ids=old['query_ids'],preparation_wall_seconds=time.perf_counter()-start,
        preparation_cpu_seconds=time.process_time()-cpu)


def verify(value,expected,row):
    controls=parent.control_at({'priced_fine075':expected},row)['priced_fine075']
    assert set(value)==set(controls)
    for key in value:np.testing.assert_array_equal(value[key],controls[key])
    assert len(value['loaded_leaves'])==expected['loaded_leaf_count'][row]
    assert len(value['marked_leaves'])==expected['marked_leaf_count'][row]


def describe(times):
    times=np.asarray(times);assert times.shape==(3,512,2,2) and np.isfinite(times).all() and (times>0).all()
    med=np.median(times,axis=0);cpu=times[:,:,:,1]
    per_pass=cpu.sum(1)[:,1]/cpu.sum(1)[:,0]
    return dict(total_cpu_ratio=float(cpu[:,:,1].sum()/cpu[:,:,0].sum()),
        each_pass_total_cpu_ratios=per_pass.tolist(),
        p95_query_median_cpu_ratio=float(np.quantile(med[:,1,1],.95)/np.quantile(med[:,0,1],.95)),
        per_algorithm=[dict(algorithm=algorithm,wall=inherited.describe(times[:,:,i,0]),cpu=inherited.describe(times[:,:,i,1]))
            for i,algorithm in enumerate(ALGORITHMS)])


def checks(summary,identical):
    return dict(all_outputs_identical=bool(identical),
        total_cpu=bool(summary['total_cpu_ratio']<=GATES['maximum_total_cpu_ratio']),
        every_pass_cpu=bool(max(summary['each_pass_total_cpu_ratios'])<=GATES['maximum_each_pass_total_cpu_ratio']),
        p95_cpu=bool(summary['p95_query_median_cpu_ratio']<=GATES['maximum_p95_query_median_cpu_ratio']))


def numerical_sources():
    return [Path(m.__file__) for m in [core,core.finecore,core.mixedcore,inherited,parent]]+parent.numerical_sources()


def validate():
    parent.validate();inherited.validate();q=read(QUAL)
    assert q['status']=='passed' and q['producer']==bind(__file__) and q['source']==bind(q['source']['path'])
    assert q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    r=read(INTENT);assert r['gates']==GATES and r['algorithms']==ALGORITHMS
    if MASTER.exists():assert read(MASTER)['source']==bind(__file__) and read(MASTER)['qualification']==bind(QUAL)


def run(support,count):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);validate();c=case(support,count);reg=read(c['cost_registration'])
    assert reg['master']==bind(MASTER);start=time.perf_counter();cpu=time.process_time()
    data=context(support,count);assert data['inputs']==reg['inputs'];x=data['algorithm_inputs'];expected=data['expected']
    assert 'masks' not in x and 'expected' not in x and 'reg' not in x
    branches=np.empty(4096,np.int8);remaining=np.empty(4096,np.int64);bound_value=np.full(4096,np.nan)
    validation_start=time.perf_counter();validation_cpu=time.process_time()
    for row in range(4096):
        baseline,_=core.pipeline(x,row,False);screened,detail=core.pipeline(x,row,True)
        verify(baseline,expected,row);verify(screened,expected,row)
        branches[row]=BRANCHES.index(detail['branch']);remaining[row]=detail['remaining_payload']
        if detail['bound'] is not None:bound_value[row]=detail['bound']['numerator']/detail['bound']['denominator']
    validation_wall=time.perf_counter()-validation_start;validation_cpu=time.process_time()-validation_cpu
    print('R45 full production records replayed',c['key'],4096*2,'pipelines',flush=True)
    rows=np.asarray(read(INTENT)['sampling']['rows'],np.int64);assert rows.shape==(512,)
    timings=np.empty((3,512,2,2),np.float64)
    for repeat in range(3):
        rng=np.random.default_rng(20261025+repeat)
        for j in rng.permutation(len(rows)):
            row=int(rows[j])
            for algorithm in rng.permutation(2):
                wall=time.perf_counter();cp=time.process_time()
                value,detail=core.pipeline(x,row,bool(algorithm))
                timings[repeat,j,algorithm]=[time.perf_counter()-wall,time.process_time()-cp]
                verify(value,expected,row)
                if algorithm:assert BRANCHES.index(detail['branch'])==branches[row]
        print('R45 timing pass',c['key'],repeat+1,flush=True)
    summary=describe(timings);gate=checks(summary,True)
    folder=c['output'].parent;folder.mkdir(parents=True,exist_ok=True);out=folder/'timings.npz';assert not out.exists()
    np.savez(out,rows=rows,query_ids=data['query_ids'][rows],pipeline_seconds=timings,
        branches=branches,remaining_payload=remaining,coarse_bound=bound_value)
    immutable(c['output'],dict(status='complete',master=bind(MASTER),registration=bind(c['cost_registration']),source=bind(__file__),
        inputs=data['inputs'],identity=data['identity'],support_rows=int(support)*1000000,reference_rows=int(count),
        algorithms=ALGORITHMS,clocks=['wall','cpu'],branch_names=BRANCHES,arrays=bind(out),summary=summary,
        gate_checks=gate,gate_passed=all(gate.values()),all4096_full_records_identical=True,
        full_validation_pipeline_replays=8192,timed_pipeline_replays=3072,
        branch_counts={name:int((branches==i).sum()) for i,name in enumerate(BRANCHES)},
        preparation_wall_seconds=data['preparation_wall_seconds'],preparation_cpu_seconds=data['preparation_cpu_seconds'],
        validation_wall_seconds=validation_wall,validation_cpu_seconds=validation_cpu,
        timing_scope=read(INTENT)['timing_scope'],uncertainty=read(INTENT)['uncertainty'],
        all_quality_metrics_inherited_unchanged=True,protected_roles_opened=False,
        total_cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.perf_counter()-start,completed_utc=now()))
    print('R45 cached pipeline cost',c['key'],summary['total_cpu_ratio'],gate,flush=True)


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        d=read(BASE/'transfer-admitted.json');assert d['transfer_admitted'] and d['master']==bind(MASTER)
    if c['cost_registration'].exists():return
    frozen=next(v for v in read(MASTER)['cases'] if v['key']==c['key'])
    assert frozen['inputs']==context(support,count)['inputs']
    immutable(c['cost_registration'],dict(status='registered',master=bind(MASTER),inputs=frozen['inputs'],source=bind(__file__),registered_utc=now()))
    job('r45-'+c['key'],[PYTHON,'-m',MODULE+'.screened_incumbent_routing','run',support,count],
        seconds=600,threads=4,memory=8,disk=.02,outputs=[c['output']],
        dependencies=[MASTER,QUAL,c['cost_registration'],c['routes'],c['source_index'],c['coarse_source_index']],priority=40)
    if (c['support'],c['count'])==CASES[0]:
        job('r45-close-initial',[PYTHON,'-m',MODULE+'.screened_incumbent_routing','close_initial'],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[c['output']],priority=39)


def close_initial():
    validate();c=case(*CASES[0]);d=read(c['output']);assert d['master']==bind(MASTER)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',master=bind(MASTER),initial=bind(c['output']),
        transfer_admitted=d['gate_passed'],policy=read(INTENT)['scale_policy'],completed_utc=now()))


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),
        gates=GATES,cases=q['cases'],bound_sources=q['bound_sources'],registered_utc=now()))
    stage(*CASES[0])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
