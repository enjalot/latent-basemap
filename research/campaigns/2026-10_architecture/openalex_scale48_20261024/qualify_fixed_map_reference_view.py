"""R58 full publication, known-control, population identity and dispatch audit."""
from .common import *
from . import fixed_map_reference_view as e
from . import fixed_map_reference_view_core as core
from .fixed_map_reference_view_checks import run as core_checks
from .query_window_fusion_checks import rejected
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from experiments.benchmark_20261019.truth import array_sha256
import multiprocessing as mp
import numpy as np
import tempfile
import time


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();e.parent.validate();checks=core_checks();contexts={str(s):e.context(s) for s in [2,4]}
    actual=0;arraychecks=0
    for support in [2,4]:
        x=contexts[str(support)];refs=e.array(x['inputs']['reference_coordinates']);ids=e.array(x['inputs']['ids']);n=4000000;ri=ids[:n]
        order=np.argsort(ri,kind='stable');positions=np.arange(n,dtype=np.int64)
        for arm in core.METHODS:
            control=read(x['controls'][arm]['path']);a={k:e.array(v) for k,v in control['arrays'].items()};queries=e.array(x['placements'][arm])
            tpos=order[np.searchsorted(ri[order],a['truth_ids'])]
            for row in np.linspace(0,4095,6,dtype=int):
                first,last=a['truth_offsets'][row:row+2];v=core.score(queries[row],refs,positions,ri,tpos[first:last],a['truth_weights'][first:last],int(ids[n+row]))
                for key,value in v.items():
                    expected=a[key][first:last] if key in ['rank_strictly_closer','rank_tie_count'] else a[key][row]
                    np.testing.assert_array_equal(value,expected);arraychecks+=1
                actual+=1
    rng=np.random.default_rng(58026);nfit=512;n=128;nq=3;refs=rng.uniform(-1,1,(nfit,2));refs[3:7]=refs[2]
    queries={a:rng.uniform(-1,1,(nq,2)) for a in core.METHODS};ri=rng.permutation(nfit).astype(np.int64)+1000;qi=np.arange(nq,dtype=np.int64)+9999
    truthpos=np.tile(np.r_[np.arange(14),70,71],nq);weights=np.tile(np.r_[np.ones(14),.5,.5],nq);offsets=np.arange(0,len(truthpos)+1,16,dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix='r58-qualification-',dir=ROOT/'data') as temporary:
        folder=Path(temporary);saved=e.save_arrays(folder/'inputs',dict(refs=refs,ids=np.r_[ri,qi],**queries))
        truthfile=folder/'truth/truth.json';immutable(truthfile,dict(status='synthetic'));tp=bind(truthfile)
        identity=dict(dataset='openalex-denseon',model='synthetic4m',fit=dict(path='synthetic-fit',sha256='synthetic'),truth=tp,query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri[:n])))
        controls={}
        for arm in core.METHODS:
            path=folder/'controls'/(arm+'.json');immutable(path,dict(identity=identity));controls[arm]=bind(path)
        x=dict(inputs=dict(reference_coordinates=saved['refs'],ids=saved['ids']),placements={a:saved[a] for a in core.METHODS},controls=controls,truths={str(n):dict(metadata=tp)})
        config=dict(count=n,fitted_count=nfit,context=x);e.worker_init(config,truthpos,offsets,weights)
        forward=e.score_rows(range(nq));reverse=e.score_rows(range(nq-1,-1,-1))[::-1]
        with mp.get_context('spawn').Pool(2,initializer=e.worker_init,initargs=(config,truthpos,offsets,weights)) as pool:
            spawned=list(pool.map(e.score_rows,[[r] for r in range(nq)]))
        for (row,values,_),(back,replayed,_) in zip(forward,reverse):
            assert row==back;single=e.score_rows([row])[0][1]
            for arm,a in values.items():
                for k,v in a.items():
                    for other in [replayed[arm][k],single[arm][k],spawned[row][0][1][arm][k]]:np.testing.assert_array_equal(v,other)
        registration=folder/'registration.json';immutable(registration,dict(status='synthetic'));reg=dict(context=x)
        c=dict(key='synthetic-view',count=n,support=2,folder=folder/'case',registration=registration,scores=folder/'case/scores.json',density=folder/'case/density.json')
        metadata=dict(query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri[:n])))
        scorer=injected(e.score,validated_case=lambda s,n:(c,reg),QUERY_COUNT=nq,FITTED_COUNT=nfit,_load_truth_panel=lambda p:(metadata,dict(offsets=offsets,ids=ri[truthpos],weights=weights)))
        scorer(2,n);result=read(c['scores']);assert set(result['scores'])==set(core.METHODS)
        for arm,b in result['scores'].items():
            score=read(b['path']);assert score['identity']['fitted_reference_count']==nfit and score['identity']['evaluated_reference_count']==n
            assert score['reference_coordinate_slice']==[0,n] and score['full_population_budget_denominator']==n
            a={k:e.array(v) for k,v in score['arrays'].items()};inv=e.inverse.inverse(a);assert inv['budgets'].shape==(nq,4)
            for row,values,_ in forward:
                first,last=offsets[row:row+2]
                for key,v in values[arm].items():np.testing.assert_array_equal(v,a[key][first:last] if key in ['rank_strictly_closer','rank_tie_count'] else a[key][row])
        anchor=np.arange(32,dtype=np.int64);source_arrays=e.save_arrays(folder/'source',dict(ids=np.arange(64,dtype=np.int64),radii=np.linspace(.1,1,64),anchor_rows=anchor,anchor_ids=ri[anchor]))
        source=folder/'source.json';immutable(source,dict(ids=source_arrays['ids'],radii=source_arrays['radii']))
        shared=folder/'matched.json';immutable(shared,dict(anchor_rows=source_arrays['anchor_rows']))
        x.update(source_density={str(n):bind(source)},matched_sources={str(n):bind(shared)},matched_anchor_rows=source_arrays['anchor_rows'],matched_anchor_ids=source_arrays['anchor_ids'])
        density=injected(e.density,validated_case=lambda s,n:(c,reg),FITTED_COUNT=nfit);density(2,n)
        d=read(c['density']);assert d['reference_count']==n and not d['subset_tissue_and_region_purity_inherited'];assert len(d['local_dimension'])==3
        for name in ['mean15','radius15','neighbor_radii','local_dimension','local_dimension_defined']:
            np.testing.assert_array_equal(e.array(d['arrays'][name]),core.neighbors(refs[:n],anchor,workers=1)[name])
        guard_root=folder/'prospective'
        def guard_case(s,n):
            f=guard_root/str(s);return dict(folder=f,scores=f/'scores.json',density=f/'density.json',diagnostics=f/'diagnostics.json')
        guard=injected(e.assert_unopened,case=guard_case);guard();p=guard_case(2,1000000)['folder'];p.mkdir(parents=True)
        rejected(guard);p.rmdir();guard()
    stored={};jobs={};q=dict(contexts=contexts,bound_sources=[])
    def fake_bind(path):
        key=str(path)
        if key in stored:return dict(path=key,sha256=hashlib.sha256(json.dumps(stored[key],sort_keys=True).encode()).hexdigest())
        if Path(path).exists():return bind(path)
        return dict(path=key,sha256='fixture-'+hashlib.sha256(key.encode()).hexdigest())
    def reader(path):
        key=str(path)
        if key==str(e.QUAL):return q
        return stored[key] if key in stored else read(path)
    def publication(path,value):
        key=str(path);assert key not in stored;stored[key]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs;jobs[identifier]=dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])))
    env=dict(validate=lambda:None,read=reader,bind=fake_bind,immutable=publication,job=capture)
    stage=injected(e.stage,**env);admit=injected(e.admit,**env,stage=stage);admit();assert len(jobs)==20
    outputs=[o for j in jobs.values() for o in j['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    for s,n in e.CASES:
        c=e.case(s,n);prefix='r58-'+c['key']
        for name in ['density','diagnostics','reuse_controls' if n==e.FITTED_COUNT else 'score']:
            assert (str(e.FORECAST) in jobs[prefix+'-'+name]['dependencies'])==(n==1000000)
    for s in [2,4]:
        for n in [2000000,4000000]:
            for k in ['scores','density']:assert str(e.case(s,n)[k]) in jobs['r58-forecast1m']['dependencies']
    assert e.nullable([np.nan,1.])==[None,1.] and e.intervals(np.array([[np.nan,1.],[np.nan,2.]]))[0]['finite_draws']==0
    e.assert_unopened()
    immutable(e.QUAL,dict(status='passed',source=bind(__file__),producer=bind(e.__file__),intent=bind(e.INTENT),
        bound_sources=[bind(p) for p in e.numerical_sources()]+[bind(Path(__file__).with_name('fixed_map_reference_view_checks.py'))],contexts=contexts,
        independent_oracles=checks,actual_known4m_control_queries=actual,actual_known4m_control_array_checks=arraychecks,
        full_synthetic_score_and_density_publication=True,serial_reversed_single_spawned_identical=True,synthetic_published_scores=6,
        original4m_fit_vs_evaluation_prefix_count_verified=True,full_subset_truth_ID_and_original_owner_containment=True,
        prospective_guard_rejects_even_empty_partial1m_directory=True,twenty_virtual_jobs_and_all_prospective_dependencies_verified=True,
        new_actual1m_or2m_view_outcomes_opened=False,source_vectors_or_protected_roles_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R58 qualified: full score/density publication,24 actual4M controls, prospective guards and20 virtual jobs.',flush=True)


if __name__=='__main__':run()
