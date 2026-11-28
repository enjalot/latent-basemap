"""R64 exhaustive sampling, complete publication and prospective-order checks."""
from .common import *
from . import rarefaction_radius_scaling as e
from . import rarefaction_radius_core as core
from .rarefaction_radius_checks import core_oracles
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import tempfile
import time


def rejected(fn):
    try:fn()
    except (AssertionError,FileNotFoundError):return
    raise AssertionError('Expected rejection')


def capture_jobs():
    jobs=[]
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])),priority=kwargs['priority']))
    return jobs,capture


def synthetic_publication(folder):
    rng=np.random.default_rng(64027);N=64;anchors=np.array([0,3,32,63],np.int64);ids=np.arange(N,dtype=np.int64)+1000
    owner=np.repeat(np.arange(2),N//2);contexts={};cfg=dict(e.configuration(),N=N,counts=[24,32,48],K=N-1,draws=64)
    paths,cases=e.layout(folder,cfg);reg=folder/'registration.json';intent=folder/'intent.json';immutable(intent,dict(uncertainty='Synthetic fixture only'))
    fit=folder/'fit.json';immutable(fit,dict(status='synthetic',fitted_reference_count=N))
    common=e.save_arrays(folder/'shared',dict(ids=ids,anchors=anchors,anchor_ids=ids[anchors],owner=owner))
    for support in cfg['supports']:
        coords=rng.uniform(0,1,(N,2));coords[10:15]=coords[10]
        a=e.save_arrays(folder/f'map{support}',dict(coordinates=coords));full=core.neighbors(coords,anchors,k=32,workers=1)
        path=folder/f'control{support}/full.json';immutable(path,dict(arrays=e.save_arrays(path.parent,dict(neighbor_radii=full,mean15=full[:,:15].mean(1),radius15=full[:,14]))))
        prefixes={}
        for count in cfg['counts'][1:]:
            values=core.neighbors(coords,anchors,np.arange(count),k=15,workers=1);p=folder/f'control{support}/prefix{count}.json'
            immutable(p,dict(arrays=e.save_arrays(p.parent/f'ref{count}',dict(neighbor_radii=values))));prefixes[str(count)]=bind(p)
        contexts[str(support)]=dict(inputs=dict(reference_coordinates=a['coordinates'],ids=common['ids'],owner=common['owner'],parent_fit=bind(fit)),
            matched_anchor_rows=common['anchors'],matched_anchor_ids=common['anchor_ids'],full_control_density=bind(path),prefix_controls=prefixes)
    r=dict(configuration=cfg,paths=paths,cases=cases,contexts=contexts);immutable(reg,r)
    f=lambda routine:injected(routine,REG=reg,INTENT=intent,validate=lambda:None)
    f(e.sample)();sampling=read(paths['sampling'])
    for seed in cfg['seeds']:
        permutation=np.random.default_rng(seed).permutation(N)
        for count in cfg['counts']:np.testing.assert_array_equal(e.selection(sampling,f'random{seed}',count),np.sort(permutation[:count]))
    f(e.forecast)(2);assert not Path(paths['forecasts']['4']).exists()
    rejected(lambda:f(e.evaluate)(2,'prefix',24));assert all(not Path(c['folder']).exists() for c in cases)
    rejected(lambda:injected(e.dispatch,REG=reg,validate=lambda:None,job=lambda *a,**k:None)())
    f(e.forecast)(4);jobs,capture=capture_jobs();injected(e.dispatch,REG=reg,QUAL=folder/'qual.json',INTENT=intent,validate=lambda:None,job=capture)()
    assert len(jobs)==25 and all(set(paths['forecasts'].values())<=set(j['dependencies']) for j in jobs)
    assert len({o for j in jobs for o in j['spec']['expected_outputs']})==25
    controls=0;radius_checks=0
    for c in cases:
        f(e.evaluate)(c['support'],c['scheme'],c['count']);out=read(c['outcome']);x=contexts[str(c['support'])]
        coords=e.array(x['inputs']['reference_coordinates']);rows=e.selection(sampling,c['scheme'],c['count'])
        literal=np.array([sorted(np.sqrt(sum(float(a-b)**2 for a,b in zip(coords[j],coords[row]))) for j in rows if j!=row)[:15] for row in anchors])
        np.testing.assert_allclose(e.array(out['arrays']['neighbor_radii']),literal,rtol=0,atol=2e-15);radius_checks+=literal.size
        assert out['geometric_radius_diagnostic_only'] and out['no_new_retrieval_density_v3_tissue_or_purity_measurement'] and len(out['records'])==6
        assert out['identity']['fitted_reference_count']==N and out['identity']['evaluated_reference_count']==c['count']
        controls+=int(out['existing_prefix_control_replayed'])
    f(e.summarize)();summary=read(paths['summary']);assert summary['all24_registered_cells_complete']
    return dict(complete_sampling_forecast_dispatch24outcomes_and_summary=True,missing_second_forecast_blocks_outcome_and_dispatch=True,
        deterministic_nested_sampling_and_shared_IDs=True,virtual_outcome_and_summary_jobs=len(jobs),literal_published_radius_values=radius_checks,
        existing_prefix_control_replays=controls,all_models_both_radius_metrics_and_owner_sensitivity_checked=True)


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();e.parent.validate();assert not e.QUAL.exists() and not e.REG.exists() and not e.BASE.exists()
    intent=read(e.INTENT);cfg=e.configuration()
    assert cfg['N']==intent['fitted_reference_count'] and cfg['counts']==intent['evaluated_reference_counts'] and cfg['K']==intent['geometry']['full_neighbor_prefix']
    assert cfg['seeds']==intent['sampling']['random_seeds'] and cfg['schemes']==intent['sampling']['schemes'] and cfg['draws']==intent['monte_carlo']['draws']
    independent=core_oracles();contexts={str(s):e.context(s) for s in e.SUPPORTS};reference_ids=[];actual=0
    for support,x in contexts.items():
        coords=e.array(x['inputs']['reference_coordinates']);anchors=e.array(x['matched_anchor_rows']);reference_ids.append(e.array(x['inputs']['ids'])[:cfg['N']])
        rows=np.linspace(0,len(anchors)-1,8,dtype=int);radii=core.neighbors(coords,anchors[rows],k=cfg['K'],workers=1)
        old=read(x['full_control_density']['path']);np.testing.assert_array_equal(radii[:,:32],e.array(old['arrays']['neighbor_radii'])[rows]);actual+=len(rows)
    np.testing.assert_array_equal(reference_ids[0],reference_ids[1])
    # Large-population numeric/tail checks are geometry-free and open no subset outcomes.
    numerical=[]
    for n in cfg['counts']:
        for inc in [0,1]:
            weights,tail=core.inclusion_weights(cfg['N']-1,n-inc,cfg['K'],cfg['k']);assert tail['probability_insufficient_prefix']<1e-12
            quantiles=[core.rank_quantile(cfg['N']-1,n-inc,p,cfg['k']) for p in [.025,.5,.975]];assert max(quantiles)<=cfg['K']
            numerical.append(dict(count=n,included_self=inc,tail=tail,rank_quantiles=quantiles))
    with tempfile.TemporaryDirectory(prefix='r64-qualification-',dir=ROOT/'data') as temp:synthetic=synthetic_publication(Path(temp))
    jobs,capture=capture_jobs();writes=[]
    injected(e.admit,validate=lambda:None,context=lambda s:contexts[str(s)],
        read=lambda p:dict(contexts=contexts) if Path(p)==e.QUAL else read(p),bind=lambda p:dict(path=str(p),sha256='fixture') if Path(p)==e.QUAL else bind(p),
        immutable=lambda p,v:writes.append((p,v)),job=capture)()
    assert len(jobs)==4 and len(writes)==1 and all('-forecast-' in j['spec']['id'] or j['spec']['id'] in ['r64-radius-sampling','r64-radius-dispatch'] for j in jobs)
    assert not any('-evaluate' in j['spec']['id'] for j in jobs)
    immutable(e.QUAL,dict(status='passed',source=bind(__file__),producer=bind(e.__file__),core=bind(core.__file__),intent=bind(e.INTENT),contexts=contexts,
        bound_sources=[bind(p) for p in [Path(core.__file__),Path(__file__).with_name('rarefaction_radius_checks.py'),Path(e.parent.__file__),Path(e.parent.core.__file__),Path(e.family_summary.__code__.co_filename)]],
        independent=independent,synthetic=synthetic,actual_full4m_anchor_geometry_replays=actual,large_population_numeric_checks=numerical,
        virtual_initial_jobs=len(jobs),no_actual_new_subset_neighbor_outcomes_opened=True,no_queue_written=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R64 fully qualified',actual,'actual4M anchor controls',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
