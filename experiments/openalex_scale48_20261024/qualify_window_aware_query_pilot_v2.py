"""Replay the R48 projection failure and qualify its narrow, versioned repair."""
from .common import *
from . import window_aware_query_pilot_v2 as experiment
from . import window_aware_query_core_v2 as core
from . import qualify_window_aware_query_pilot as oldchecks
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import multiprocessing as mp
import numpy as np
import tempfile


def fixture_init(config):
    oldchecks.FIXTURE=config
    f=injected(experiment.original.worker_init,Source=oldchecks.FixtureSource);f(config)
    experiment.WORK.clear();experiment.WORK.update(f.__globals__['WORK'])


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);experiment.original.validate()
    amendment=read(experiment.AMENDMENT);assert amendment['intent']==bind(experiment.original.INTENT)
    assert len(core.CHANGED_STATEMENTS)==2
    assert core.search.__code__ is core.original.search.__code__ and core.improve.__code__ is core.lines.improve.__code__
    for name in ['source_cosine','select_source','validate','assess','guarded','full_scores']:assert getattr(core,name) is getattr(core.original,name)
    witness=read(experiment.original.BASE/'positive-projection-rounding-witness.json')['witness']
    with np.load(witness['arrays']['path']) as a:
        points=a['points'];positive=points[a['positive_indices']];origin=a['origin'];direction=a['direction']
        oldchecks.rejected(lambda:core.lines.line_candidates(points,positive,origin,direction,-.1,.1))
        proposed,_=core.line_candidates(points,positive,origin,direction,-.1,.1)
        assert len(proposed)>0 and np.isfinite(proposed).all()
    rng=np.random.default_rng(48029);identity_checks=0;search_checks=0
    for n in [32,48,128,1024]:
        points=rng.normal(size=(n,2));origin=rng.normal(size=2)
        for k in [1,2,3,7,11,14,15]:
            ids=rng.choice(n,k,replace=False);positive=points[ids];delta=points-origin;pd=positive-origin
            for i in range(16):
                theta=np.pi*i/16;direction=np.array([np.cos(theta),np.sin(theta)])
                np.testing.assert_array_equal((delta[:,0]*direction[0]+delta[:,1]*direction[1])[ids],pd[:,0]*direction[0]+pd[:,1]*direction[1])
                proposed,_=core.line_candidates(points,positive,origin,direction,-.2,.2)
                actual=core.full_scores(points,proposed,positive)
                expected=np.array([oldchecks.literal(points,ids,q) for q in proposed])
                np.testing.assert_allclose(actual,expected,rtol=0,atol=3e-15);identity_checks+=1
    for k in [0,1,2,7,14,15]:
        points=rng.uniform(.05,.95,(96,2));points[48:,0]+=2
        owner=np.arange(96)<48;own=np.arange(15);window=np.r_[np.arange(k),np.arange(48,48+15-k)]
        initial=np.array([.4,.4]);radius=.2;lower=np.zeros(2);upper=np.nextafter(np.ones(2),lower)
        for arm in core.SEARCH_ARMS:
            result=core.search(points,owner,own,window,initial,radius,lower,upper,arm)
            p=own if arm=='owner15_extra2' else window[owner[window]] if arm=='window15_ownerneg' else window
            negatives=points if arm=='window15_windowneg' else points[owner]
            local=p if arm=='window15_windowneg' else np.searchsorted(np.flatnonzero(owner),p)
            actual=result['objective_scores'];expected=[oldchecks.literal(negatives,local,q) for q in np.vstack([initial,result['stages']])]
            np.testing.assert_allclose(actual,expected,rtol=0,atol=3e-15)
            assert (np.diff(actual)>=0).all();search_checks+=1
    with tempfile.TemporaryDirectory(prefix='r48-projection-v2-',dir=ROOT/'data') as temp:
        folder=Path(temp);n=128;nq=3;owners=np.repeat(np.arange(4),32)
        points=rng.uniform(.05,.95,(n,2));points[:,0]+=2*owners
        initial=np.array([[.2+2*j,.3] for j in range(nq)]);positive=np.array([np.arange(15)+32*j for j in range(nq)])
        oldproxy=np.zeros((nq,2))
        for row in range(nq):oldproxy[row,1]=core.full_scores(points[owners==row],initial[row:row+1],points[positive[row]])[0]
        values=dict(points=points,ids=np.r_[np.arange(n)+100,np.arange(nq)+9999].astype(np.int64),owners=np.r_[owners,np.arange(nq)],
            owner_positive=positive,lower=np.c_[2*np.arange(4),np.zeros(4)],upper=np.c_[2*np.arange(4)+1,np.ones(4)],
            radius=np.full(nq,.15),initial=initial,original_proxy=oldproxy,order=np.arange(n),offsets=np.arange(0,n+1,32),
            masks=np.ones((nq,4),bool),loaded=np.full(nq,n))
        arrays={}
        for key,v in values.items():p=folder/(key+'.npy');np.save(p,v);arrays[key]=bind(p)
        manifest=folder/'manifest.json';immutable(manifest,dict(synthetic=True))
        sv=folder/'source.npy';qv=folder/'queries.npy';np.save(sv,rng.normal(size=(n,17)));np.save(qv,rng.normal(size=(nq,17)))
        config=dict(reference_count=n,source_manifest=bind(manifest),role='ref_heldout',arrays=arrays,source_vectors=bind(sv),query_vectors=bind(qv))
        fixture_init(config);forward=[experiment.task(i) for i in range(nq)];reverse=[experiment.task(i) for i in range(nq-1,-1,-1)][::-1]
        with mp.get_context('spawn').Pool(2,initializer=fixture_init,initargs=(config,)) as pool:spawned=pool.map(experiment.task,range(nq))
        for i in range(nq):
            for other in [reverse[i],spawned[i],experiment.task(i)]:oldchecks.equivalent(forward[i],other)
        experiment.WORK['source'].close()
    oldq=read(experiment.original.QUAL);initial=experiment.original.context(2,1000000)
    assert initial==oldq['initial_context']
    assert experiment.routine().__code__ is experiment.original.run.__code__
    jobs=[];writes=[]
    def capture(identifier,argv,**kwargs):
        assert identifier=='r48-window-aware-query-source-pilot-projection-v2' and argv[2]==MODULE+'.window_aware_query_pilot_v2'
        assert experiment.AMENDMENT in kwargs['dependencies']
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(spec)
    class Producer:
        job=staticmethod(capture)
    retry=injected(experiment.retry_job,original=Producer)
    staged=injected(experiment.original.stage,validate=lambda:None,context=lambda s,n:initial,REG=experiment.REG,QUAL=experiment.QUAL,
        BASE=experiment.BASE,OUT=experiment.OUT,core=core,job=retry,
        read=lambda p:dict(initial_context=initial) if Path(p)==experiment.QUAL else read(p),
        bind=lambda p:dict(path=str(p),sha256='fixture') if Path(p)==experiment.QUAL else bind(p),immutable=lambda p,v:writes.append((p,v)))
    staged();assert len(jobs)==len(writes)==1 and jobs[0]['expected_outputs']==[str(experiment.OUT)]
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),core=bind(core.__file__),
        amendment=bind(experiment.AMENDMENT),bound_sources=[bind(experiment.original.__file__),bind(core.original.__file__),bind(core.lines.__file__),
            bind(experiment.original.QUAL),bind(oldchecks.__file__)],initial_context=initial,
        original_assertion_failure_reproduced_and_fixed=True,exactly_two_projection_expressions_changed=True,
        positive_reference_projection_identity_and_literal_scoring_checks=identity_checks,
        variable_positive_count_constrained_searches=search_checks,synthetic_worker_order_single_and_spawn_replays=3,
        original_publisher_code_reused=True,source_lookup_and_all_original_gates_unchanged=True,virtual_jobs=1,
        original_failed_attempt_and_cost_retained=True,no_new_actual_corrected_run_outcomes_opened=True,no_queue_written=True,completed_utc=now()))
    print('R48 projection repair qualified:',identity_checks,'projection/scoring checks,',search_checks,'variable-positive searches and3worker replays.',flush=True)


if __name__=='__main__':run()
