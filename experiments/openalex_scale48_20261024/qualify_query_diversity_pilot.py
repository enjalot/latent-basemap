"""Independent determinant, literal rank, replay and admission checks for R49."""
from .common import *
from . import query_diversity_pilot as experiment
from . import query_diversity_core as core
from . import query_multistart_core_v2 as four
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import itertools
import multiprocessing as mp
import numpy as np


def literal(points,positive,query):
    d=np.array([sum(float(x-y)**2 for x,y in zip(p,query)) for p in points]);result=0.
    for p in positive:
        dp=sum(float(x-y)**2 for x,y in zip(p,query));strict=int((d<dp).sum());ties=int((d==dp).sum())
        assert ties>0;result+=min(1.,max(0.,(15-strict)/ties))
    return result/15


def determinant_oracle(coordinates,values,centers):
    n=len(values);sigma=np.median([sum(float(x-y)**2 for x,y in zip(centers[i],centers[j]))**.5
        for i in range(n) for j in range(i+1,n) if not np.array_equal(centers[i],centers[j])])
    best=None;best_value=-np.inf
    for subset in itertools.combinations(range(n),4):
        matrix=np.array([[np.exp(-sum(float(x-y)**2 for x,y in zip(coordinates[i],coordinates[j]))/(2*sigma*sigma))+
            (1e-12 if i==j else 0.) for j in subset] for i in subset])
        value=8*sum(float(values[i]) for i in subset)+np.log(np.linalg.det(matrix))
        if value>best_value:best=subset;best_value=value
    return np.array(best),best_value


def run():
    experiment.parent.single_thread();rng=np.random.default_rng(49027);intent=read(experiment.INTENT)
    assert [v['arm'] for v in intent['policies']]==core.ARMS
    forecast=read(experiment.FORECAST);assert forecast['intent']==bind(experiment.INTENT)
    assert forecast['source']==bind(Path(__file__).with_name('query_diversity_forecast.py'))
    determinant_checks=0
    for n in [5,8,15]:
        for _ in range(4):
            centers=rng.normal(size=(n,2));coordinates=centers+rng.normal(scale=.1,size=(n,2));values=rng.uniform(0,1,n)
            got,diagnostic=core.diverse_survivors(coordinates,values,centers);expected,objective=determinant_oracle(coordinates,values,centers)
            np.testing.assert_array_equal(got,expected);np.testing.assert_allclose(diagnostic['objective'],objective,rtol=0,atol=2e-9)
            shifted,_=core.diverse_survivors(3*coordinates+2,values,3*centers+2);np.testing.assert_array_equal(shifted,got)
            determinant_checks+=1
    for n in range(1,5):
        chosen,d=core.diverse_survivors(np.zeros((n,2)),np.zeros(n),np.zeros((n,2)));np.testing.assert_array_equal(chosen,np.arange(n))
    values=np.array([.2,.7,.7,.1,.7,.7,.7,.3]);z=np.zeros((8,2))
    np.testing.assert_array_equal(core.diverse_survivors(z,values,z)[0],[1,2,4,5])
    # Fully collapsed endpoints still have a positive regularized determinant.
    centers=rng.normal(size=(8,2));chosen,d=core.diverse_survivors(z,np.ones(8)*.5,centers)
    np.testing.assert_array_equal(chosen,[0,1,2,3]);assert np.isfinite(d['objective'])
    fixtures=[];literal_checks=0;uniform_replays=0
    for seed in [7,19,42]:
        rr=np.random.default_rng(seed);points=rr.uniform(.05,.95,(64,2));points[0]=0.;points[1]=1.
        positive=points[:15].copy();initial=positive[0].copy();lower=np.zeros(2);upper=np.ones(2)
        for radius in [.05,0.]:
            args=(points,positive,initial,radius,lower,upper)
            h=core.racing.optimize(*args,'halving8to4')['coordinates']
            outputs={a:core.optimize(points,positive,initial,h,radius,lower,upper,a) for a in core.ARMS}
            for arm,result in outputs.items():
                expected=literal(points,positive,result['coordinates'])
                np.testing.assert_allclose(result['proxy'],expected,rtol=0,atol=2e-15);literal_checks+=1
                assert ((result['coordinates']>=lower)&(result['coordinates']<=upper)).all()
            for arm in core.ELIGIBLE:assert outputs[arm]['proxy']>=outputs['halving8to4_replay']['proxy']
            assert all(outputs['uniform15']['proxy']>=v['proxy'] for v in outputs.values())
            for limit in [4,6,8]:
                got=core.expanded(*args,'uniform15',limit=limit)
                if limit==4:
                    old=four.optimize(*args);np.testing.assert_array_equal(got['coordinates'],old[0][-1]);assert got['proxy']==old[1][-1]
                else:
                    old=core.racing.optimize(*args,'uniform'+str(limit))
                    experiment.equal({k:v for k,v in got.items() if k!='diversity'},old)
                uniform_replays+=1
            fixtures.append((points,positive,initial,h,radius,lower,upper,outputs))
    for points,positive,initial,h,radius,lower,upper,outputs in fixtures[::-1]:
        for a,v in outputs.items():experiment.equal(core.optimize(points,positive,initial,h,radius,lower,upper,a),v)
    duplicate=np.repeat([[.25,.25]],15,axis=0);points=np.r_[duplicate,rng.uniform(.4,.9,(33,2))]
    for arm in core.ARMS:
        v=core.optimize(points,duplicate,duplicate[0],duplicate[0],0.,np.zeros(2),np.ones(2),arm)
        assert v['sweeps']==2 and len(v['seed_indices'])==1;np.testing.assert_array_equal(v['coordinates'],duplicate[0])
    points,positive,initial,h,radius,lower,upper,_=fixtures[0]
    args=(np.array([7,18]),points,np.array([positive,positive[::-1]]),np.array([initial,initial]),np.full(2,radius),
        np.array([lower,lower]),np.array([upper,upper]),np.array([h,h]))
    singles=[(np.array([row]),args[1],*[v[i:i+1] for v in args[2:]]) for i,row in enumerate(args[0])]
    forward=experiment.task(args);reverse=[v for a in singles[::-1] for v in experiment.task(a)][::-1]
    with mp.get_context('spawn').Pool(2,initializer=experiment.parent.single_thread) as pool:
        spawned=[v for block in pool.map(experiment.task,singles) for v in block]
    for left,right,other in zip(forward,reverse,spawned):
        assert left[0]==right[0]==other[0]
        for arm in core.ARMS:
            for candidate in [right,other]:experiment.equal(experiment.comparable(left[1][arm]),experiment.comparable(candidate[1][arm]))
    initial_context=experiment.context(2,1000000);rows=np.asarray(intent['pilot']['rows'],np.int64)
    x=experiment.shards.source_inputs(2,1000000,rows)
    arrays={a:{k:np.load(b['path'],mmap_mode='r') for k,b in v.items()} for a,v in initial_context['arrays'].items()}
    actual=0
    for row in rows[:16]:
        args=next(a for a in x['tasks'] if row in a[0]);i=int(np.flatnonzero(args[0]==row)[0])
        for a in ['halving8to4','uniform8']:
            value=core.racing.optimize(args[1],args[2][i],args[3][i],args[4][i],args[5][i],args[6][i],a)
            experiment.control_check(value,arrays[a],int(row));actual+=1
    assert all(experiment.source_checks(.005,2.).values())
    assert not all(experiment.source_checks(np.nextafter(.005,0),2.).values())
    assert not all(experiment.source_checks(.005,np.nextafter(2.,3.)).values())
    jobs=[];writes=[]
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(spec)
    injected(experiment.stage,validate=lambda:None,context=lambda s,n:initial_context,
        read=lambda p:dict(initial_context=initial_context,initial_source_inputs=x['inputs']) if Path(p)==experiment.QUAL else read(p),
        bind=lambda p:dict(path=str(p),sha256='fixture') if Path(p)==experiment.QUAL else bind(p),
        immutable=lambda p,v:writes.append((p,v)),job=capture)()
    assert len(jobs)==len(writes)==1 and jobs[0]['seconds']==600 and jobs[0]['threads']==4 and jobs[0]['memory_gib']==6
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),core=bind(core.__file__),
        intent=bind(experiment.INTENT),forecast=bind(experiment.FORECAST),
        bound_sources=[bind(Path(__file__).with_name(k+'.py')) for k in ['query_racing','query_racing_core','query_racing_shards',
            'query_lines_core','query_multistart_core','query_multistart_core_v2','query_diversity_forecast']]+
            [bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py')],
        initial_context=initial_context,initial_source_inputs=x['inputs'],independent_determinant_oracles=determinant_checks,
        literal_fractional_tie_rank_checks=literal_checks,unchanged_uniform_four_six_eight_replays=uniform_replays,
        exact_survivor_ties_and_degenerate_kernel_fallbacks=True,zero_radius_collapsed_anchors_and_inclusive_bounds=True,
        synthetic_reversed_single_and_spawned_request_replays=2,actual_existing_control_replays=actual,
        all_original_source_input_metadata_replayed=True,three_source_gate_boundary_checks=True,virtual_jobs=1,
        no_new_actual_15_start_treatment_opened=True,no_queue_written=True,completed_utc=now()))
    print('R49 qualified:',determinant_checks,'determinant oracles,',literal_checks,'literal ranks,',uniform_replays,'nested-start replays,',actual,'actual frozen controls.',flush=True)


if __name__=='__main__':run()
