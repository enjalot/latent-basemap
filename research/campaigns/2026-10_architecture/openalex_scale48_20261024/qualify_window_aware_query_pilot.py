"""Independent source-cosine, constrained search and isolated worker checks."""
from .common import *
from . import window_aware_query_pilot as experiment
from . import window_aware_query_core as core
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import multiprocessing as mp
import numpy as np
import tempfile


def rejected(f):
    try:f()
    except (AssertionError,ValueError):return
    raise AssertionError('Invalid input accepted')


def literal(points,positive,query):
    d=np.array([sum(float(x-y)**2 for x,y in zip(p,query)) for p in points]);value=0.
    for pos in positive:
        strict=int((d<d[pos]).sum());ties=int((d==d[pos]).sum());value+=min(1.,max(0.,(15-strict)/ties))
    return value/15


class FixtureSource:
    def __init__(self,dataset):
        assert dataset=='openalex-denseon';self.path=Path(FIXTURE['source_manifest']['path'])
        self.refs=np.load(FIXTURE['source_vectors']['path']);self.queries=np.load(FIXTURE['query_vectors']['path'])
        self.ids=np.load(FIXTURE['arrays']['ids']['path']);self.n=FIXTURE['reference_count'];self.closed=False
    def arrays(self,role):
        assert role in ['ref_heldout','dev_queries']
        ids=self.ids[:self.n] if role=='ref_heldout' else self.ids[self.n:]
        return np.arange(len(ids)),ids
    def vectors(self,role,selection):
        assert role in ['ref_heldout','dev_queries'] and not self.closed
        return (self.refs if role=='ref_heldout' else self.queries)[selection].copy()
    def close(self):self.closed=True


def fixture_init(config):
    global FIXTURE
    FIXTURE=config
    f=injected(experiment.worker_init,Source=FixtureSource);f(config)
    experiment.WORK=f.__globals__['WORK']


def equivalent(a,b):
    assert a['row']==b['row']
    for key in ['query_id','source_positions','source_distances','loaded_count','owner_count','window_positive_owner_count','guard_accepted','new_source_vector_count','source_scalar_values_read']:
        np.testing.assert_array_equal(a[key],b[key])
    for arm in core.ARMS:
        for key in ['coordinates','proxy','proposals']:
            np.testing.assert_array_equal(a['arms'][arm][key],b['arms'][arm][key])


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);rng=np.random.default_rng(48027);intent=read(experiment.INTENT)
    assert [p['arm'] for p in intent['policies']]==core.ARMS
    cosine_checks=0;ranking_checks=0
    for dimension in [3,17,768]:
        for _ in range(8):
            q=rng.normal(size=dimension);x=rng.normal(size=(48,dimension));x[2:8]=x[1]
            d=core.source_cosine(q,x)
            literal_distance=np.array([1.-np.clip(sum(float(a*b) for a,b in zip(v,q))/(sum(float(a*a) for a in v)**.5*sum(float(a*a) for a in q)**.5),-1,1) for v in x])
            np.testing.assert_allclose(d,literal_distance,rtol=0,atol=3e-14)
            chunked=np.r_[core.source_cosine(q,x[:7]),core.source_cosine(q,x[7:31]),core.source_cosine(q,x[31:])]
            np.testing.assert_array_equal(chunked,d);cosine_checks+=1
            ids=rng.permutation(48).astype(np.int64)+100;query_id=int(ids[9]);selected=core.select_source(d,ids,query_id)
            expected=np.array(sorted([i for i in range(48) if ids[i]!=query_id],key=lambda i:(d[i],int(ids[i])))[:15])
            np.testing.assert_array_equal(selected,expected)
            order=rng.permutation(48);permuted=core.select_source(d[order],ids[order],query_id)
            np.testing.assert_array_equal(ids[order][permuted],ids[selected]);ranking_checks+=1
    collapsed=np.ones((40,3));d=core.source_cosine(np.ones(3),collapsed);ids=np.arange(39,-1,-1,dtype=np.int64)
    np.testing.assert_array_equal(ids[core.select_source(d,ids,0)],np.arange(1,16))
    for q,x in [(np.zeros(3),np.ones((32,3))),(np.ones(3),np.zeros((32,3))),(np.array([np.nan,1,2]),np.ones((32,3)))]:rejected(lambda:core.source_cosine(q,x))
    rejected(lambda:core.select_source(np.zeros(14),np.arange(14),99));rejected(lambda:core.select_source(np.zeros(32),np.zeros(32,dtype=int),99))
    search_checks=0
    for collapse in [False,True]:
        for zero_radius in [False,True]:
            for _ in range(3):
                points=rng.uniform(.05,.95,(48,2));points[2:6]=points[1]
                if collapse:points[:]=.5
                positive=np.arange(15);owner=np.ones(48,bool);initial=np.array([.5,.5]);radius=0. if zero_radius else .15
                outputs=[core.search(points,owner,positive,positive,initial,radius,np.zeros(2),np.ones(2),arm) for arm in core.SEARCH_ARMS]
                for result in outputs:
                    expected=[literal(points,positive,q) for q in np.vstack([initial,result['stages']])]
                    np.testing.assert_allclose(result['objective_scores'],expected,rtol=0,atol=2e-15)
                    np.testing.assert_array_equal(result['coordinates'],outputs[0]['coordinates'])
                    if zero_radius:np.testing.assert_array_equal(result['coordinates'],initial)
                    guarded,accepted=core.guarded(points,owner,positive,initial,result['coordinates']);assert accepted
                    np.testing.assert_array_equal(guarded,result['coordinates']);search_checks+=1
    points=np.r_[rng.uniform(.01,.1,(15,2)),rng.uniform(.8,.9,(32,2))];owner=np.ones(len(points),bool)
    guarded,accepted=core.guarded(points,owner,np.arange(15),np.array([.05,.05]),np.array([.85,.85]));assert not accepted
    np.testing.assert_array_equal(guarded,[.05,.05])
    # Empty in-owner window positives must leave the original query unchanged.
    owner=np.arange(len(points))<15
    empty=core.search(points,owner,np.arange(15),np.arange(15,30),np.array([.05,.05]),.1,np.zeros(2),np.ones(2),'window15_ownerneg')
    np.testing.assert_array_equal(empty['coordinates'],[.05,.05]);assert empty['proposals']==0
    contexts={};controls=0
    for support,n in experiment.parent.CASES:
        config=experiment.context(support,n);contexts[(support,n)]=config
        a={k:np.load(v['path'],mmap_mode='r') for k,v in config['arrays'].items()}
        assert a['points'].shape==(n,2) and a['initial'].shape==(4096,2)
        qowner=a['owners'][n:];assert (a['owners'][a['owner_positive']]==qowner[:,None]).all()
        assert ((a['initial']>=a['lower'][qowner])&(a['initial']<a['upper'][qowner])).all()
        if support==2 and n==1000000:
            for row in intent['pilot']['rows']:
                points=np.asarray(a['points'][a['owners'][:n]==qowner[row]])
                value=core.full_scores(points,a['initial'][row:row+1],a['points'][a['owner_positive'][row]])[0]
                np.testing.assert_array_equal(value,a['original_proxy'][row,1]);controls+=1
    with tempfile.TemporaryDirectory(prefix='r48-worker-qualification-',dir=ROOT/'data') as temp:
        folder=Path(temp);n=128;nq=3
        owners=np.repeat(np.arange(4),32);points=rng.uniform(.05,.95,(n,2));points[:,0]+=2*owners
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
            for other in [reverse[i],spawned[i],experiment.task(i)]:equivalent(forward[i],other)
        experiment.WORK['source'].close()
    assert all(experiment.source_checks(.005,-.005).values())
    assert not all(experiment.source_checks(np.nextafter(.005,0),-.005).values())
    assert not all(experiment.source_checks(.005,np.nextafter(-.005,-1)).values())
    jobs=[];writes=[];initial=contexts[(2,1000000)]
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(spec)
    injected(experiment.stage,validate=lambda:None,context=lambda s,n:initial,read=lambda p:dict(initial_context=initial) if Path(p)==experiment.QUAL else read(p),
        bind=lambda p:dict(path=str(p),sha256='fixture') if Path(p)==experiment.QUAL else bind(p),immutable=lambda p,v:writes.append((p,v)),job=capture)()
    assert len(jobs)==len(writes)==1 and jobs[0]['seconds']==600 and jobs[0]['threads']==4 and jobs[0]['memory_gib']==8
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),core=bind(core.__file__),intent=bind(experiment.INTENT),
        bound_sources=[bind(Path(__file__).with_name(k+'.py')) for k in ['query_lines_core','reference_queries','public_source','query_window_fusion','query_racing']]+
            [bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py')],
        initial_context=initial,all_four_parent_identity_and_containment_checks=True,
        independent_cosine_oracles=cosine_checks,source_selection_self_tie_and_permutation_checks=ranking_checks+1,
        literal_search_objective_checks=search_checks,identical_owner_window_and_zero_radius_and_collapse_reductions=True,
        empty_owner_positive_fallback_and_guard_rejection_verified=True,actual_original_owner_proxy_replays=controls,
        synthetic_serial_reverse_single_and_spawned_worker_replays=nq,source_access_restricted_to_declared_public_fixture_roles=True,
        three_source_gate_boundary_checks=True,virtual_jobs=1,no_new_actual_window_source_neighbors_or_treatments_opened=True,
        no_queue_written=True,completed_utc=now()))
    print('R48 source pilot qualified:',cosine_checks,'cosine oracles,',search_checks,'literal searches and',controls,'actual frozen owner proxies.',flush=True)


if __name__=='__main__':run()
