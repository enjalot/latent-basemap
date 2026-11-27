"""R64 forecast-before-outcome audit of fixed-map geometric thinning."""
from .common import *
from . import rarefaction_radius_core as core
from . import fixed_map_reference_view as parent
from .global_structure_core import family_summary
from .stage_benchmarks import job
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round64-rarefaction-radius-scaling-intent-v1.json'
QUAL=ROOT/'reports/rarefaction-radius-scaling-qualification-v1.json'
REG=ROOT/'registrations/round64-rarefaction-radius-scaling-v1.json'
BASE=ROOT/'reports/rarefaction-radius-scaling'
array=parent.array
save_arrays=parent.save_arrays
SUPPORTS=[2,4]
COUNTS=[512000,1000000,2000000]
SEEDS=[64026,64027,64028]
SCHEMES=['prefix',*[f'random{s}' for s in SEEDS]]


def context(support):
    x=parent.context(support)
    return dict(x,full_control_density=bind(parent.case(support,4000000)['density']),
        prefix_controls={str(n):bind(parent.case(support,n)['density']) for n in [1000000,2000000]})


def layout(root,config):
    root=Path(root);cases=[]
    for support in config['supports']:
        for scheme in config['schemes']:
            for n in config['counts']:
                key=f'support{support}m-{scheme}-ref{n}';folder=root/'views'/key
                cases.append(dict(key=key,support=support,scheme=scheme,count=n,folder=str(folder),outcome=str(folder/'outcome.json')))
    return dict(sampling=str(root/'sampling.json'),forecasts={str(s):str(root/'forecasts'/f'support{s}m/forecast.json') for s in config['supports']},
        dispatched=str(root/'outcomes-dispatched.json'),summary=str(root/'summary.json')),cases


def configuration():
    return dict(N=4000000,supports=SUPPORTS,counts=COUNTS,seeds=SEEDS,schemes=SCHEMES,k=15,K=2048,draws=8192)


def validate():
    parent.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['producer']==bind(__file__) and q['core']==bind(core.__file__)
    assert q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL) and r['configuration']==configuration()


def no_outcomes(r):
    assert all(not Path(c['folder']).exists() for c in r['cases'])
    assert not Path(r['paths']['dispatched']).exists() and not Path(r['paths']['summary']).exists()


def load_context(r,support):
    x=r['contexts'][str(support)]
    for b in [x['inputs'][k] for k in ['reference_coordinates','ids','owner']]+[x['matched_anchor_rows'],x['matched_anchor_ids']]:assert bind(b['path'])==b
    coords=array(x['inputs']['reference_coordinates']);N=r['configuration']['N'];ids=array(x['inputs']['ids'])[:N];owner=array(x['inputs']['owner'])[:N]
    anchors=array(x['matched_anchor_rows']);assert len(coords)==N and np.isfinite(coords).all()
    np.testing.assert_array_equal(ids[anchors],array(x['matched_anchor_ids']))
    return x,coords,ids,owner,anchors


def selection(sampling,scheme,n):
    record=sampling['selections'][scheme][str(n)]
    if record['kind']=='prefix':return np.arange(n,dtype=np.int64)
    assert bind(record['rows']['path'])==record['rows'];rows=array(record['rows']);assert len(rows)==n and (np.diff(rows)>0).all()
    return rows


def sample():
    validate();r=read(REG);cfg=r['configuration'];no_outcomes(r);path=Path(r['paths']['sampling']);assert not path.exists()
    selected=dict(prefix={str(n):dict(kind='prefix',count=n) for n in cfg['counts']});data=path.parent/'sample-indices'
    for seed in cfg['seeds']:
        permutation=np.random.default_rng(seed).permutation(cfg['N']);previous=None;scheme=f'random{seed}';selected[scheme]={}
        for n in cfg['counts']:
            rows=np.sort(permutation[:n]).astype(np.int32)
            if previous is not None:np.testing.assert_array_equal(rows[np.searchsorted(rows,previous)],previous)
            b=save_arrays(data/scheme/f'ref{n}',dict(rows=rows))['rows'];selected[scheme][str(n)]=dict(kind='random_without_replacement',rows=b,count=n,seed=seed);previous=rows
    no_outcomes(r);immutable(path,dict(status='complete',registration=bind(REG),selections=selected,nested_within_seed=True,shared_between_support_maps=True,
        no_coordinates_or_subset_neighbor_outcomes_opened=True,numpy_version=np.__version__,source=bind(__file__),completed_utc=now()))
    print('R64 sampling indices complete',flush=True)


def forecast(support):
    validate();support=int(support);r=read(REG);cfg=r['configuration'];no_outcomes(r);start=time.monotonic();cpu=time.process_time()
    sample_path=Path(r['paths']['sampling']);sampling=read(sample_path);assert sampling['registration']==bind(REG)
    x,coords,ids,owner,anchors=load_context(r,support);path=Path(r['paths']['forecasts'][str(support)]);folder=path.parent;assert not path.exists()
    radii=core.neighbors(coords,anchors,k=cfg['K'],workers=4);full=read(x['full_control_density']['path'])
    np.testing.assert_array_equal(radii[:,:cfg['k']],array(full['arrays']['neighbor_radii'])[:,:cfg['k']])
    np.testing.assert_array_equal(radii[:,:cfg['k']].mean(1),array(full['arrays']['mean15']))
    np.testing.assert_array_equal(radii[:,cfg['k']-1],array(full['arrays']['radius15']))
    delta=np.maximum(np.abs(coords[anchors]-coords.min(0)),np.abs(coords.max(0)-coords[anchors]));maximum=np.sqrt((delta*delta).sum(1))
    full_arrays=save_arrays(folder/'full-geometry',dict(neighbor_radii=radii,maximum_distance_bound=maximum,anchor_owner=owner[anchors]));models={};cases={}
    for n in cfg['counts']:
        predictions={};details={}
        for inc in [0,1]:
            p=core.population_predictions(radii,cfg['N']-1,n-inc,maximum,cfg['k'],cfg['draws'],64026000+n+inc);predictions[inc]=p
            details[str(inc)]=dict(tail=p['tail'],rank_quantiles=p['rank_quantiles'].tolist(),
                arrays=save_arrays(folder/'rank-models'/f'ref{n}-self{inc}',dict(rank_draws=p['rank_draws'],inclusion_weights=p['inclusion_weights'])))
        models[str(n)]=details
        for c in [v for v in r['cases'] if v['support']==support and v['count']==n]:
            rows=selection(sampling,c['scheme'],n);composition=core.owner_composition(owner,rows,anchors);inc=composition['included_self']
            q=lambda key:np.where(inc[:,None],predictions[1][key],predictions[0][key]) if predictions[0][key].ndim==2 else np.where(inc,predictions[1][key],predictions[0][key])
            factor=np.sqrt((cfg['N']-1)/(n-inc.astype(int)));a=dict(included_self=inc,owner_defined=composition['owner_defined'],
                radius15_homogeneous2d=radii[:,cfg['k']-1]*factor,mean15_homogeneous2d=radii[:,:cfg['k']].mean(1)*factor,
                radius15_finite_population=q('radius15_quantiles')[:,1],radius15_predictive_interval=q('radius15_quantiles')[:,[0,2]],
                mean15_finite_population=q('mean15_expected'),mean15_predictive_interval=q('mean15_mc_quantiles')[:,[0,2]],
                mean15_mc_median=q('mean15_mc_quantiles')[:,1],mean15_truncation_upper=q('mean15_expected_truncation_upper'),
                radius15_owner_adjusted2d=radii[:,cfg['k']-1]*composition['owner_factor'],mean15_owner_adjusted2d=radii[:,:cfg['k']].mean(1)*composition['owner_factor'],
                full_owner_count=composition['full_owner_count'],selected_owner_count=composition['selected_owner_count'])
            arrays=save_arrays(folder/'predictions'/c['key'],a)
            cases[c['key']]=dict(case=c,arrays=arrays,composition={k:v for k,v in composition.items() if not isinstance(v,np.ndarray)},
                selected_reference_ids_sha256=array_sha256(ids[rows]),new_size_holdout=n==cfg['counts'][0],new_population_holdout=c['scheme']!='prefix',
                already_observed_prefix_control=c['scheme']=='prefix' and str(n) in x['prefix_controls'])
    no_outcomes(r);immutable(path,dict(status='complete',registration=bind(REG),sampling=bind(sample_path),context=x,full_arrays=full_arrays,rank_models=models,cases=cases,
        original_full_geometry_replayed=True,all_new_subset_outcomes_unopened=True,protected_roles_opened=False,source=bind(__file__),core=bind(core.__file__),
        cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R64 forecast frozen',support,len(cases),flush=True)


def evaluate(support,scheme,count):
    validate();support=int(support);count=int(count);r=read(REG);cfg=r['configuration'];start=time.monotonic();cpu=time.process_time()
    forecasts={s:read(p) for s,p in r['paths']['forecasts'].items()}
    assert all(f['status']=='complete' and f['registration']==bind(REG) and f['all_new_subset_outcomes_unopened'] for f in forecasts.values())
    c=next(v for v in r['cases'] if (v['support'],v['scheme'],v['count'])==(support,scheme,count));f=forecasts[str(support)];prediction=f['cases'][c['key']]
    x,coords,ids,owner,anchors=load_context(r,support);sampling=read(r['paths']['sampling']);rows=selection(sampling,scheme,count)
    assert array_sha256(ids[rows])==prediction['selected_reference_ids_sha256'];p={k:array(b) for k,b in prediction['arrays'].items()}
    np.testing.assert_array_equal(core.included(rows,anchors),p['included_self'])
    radii=core.neighbors(coords,anchors,rows,k=cfg['k'],workers=4);observed=dict(radius15=radii[:,-1],mean15=radii.mean(1));replayed=False
    if scheme=='prefix' and str(count) in x['prefix_controls']:
        old=read(x['prefix_controls'][str(count)]['path']);np.testing.assert_array_equal(radii,array(old['arrays']['neighbor_radii'])[:,:cfg['k']]);replayed=True
    arrays=save_arrays(Path(c['folder'])/'observed',dict(neighbor_radii=radii,**observed));records=[];comparisons=[];groups=owner[anchors]
    for measure,value in observed.items():
        interval=p[measure+'_predictive_interval'];covered=(value>=interval[:,0])&(value<=interval[:,1]);logs={}
        for model in ['homogeneous2d','finite_population','owner_adjusted2d']:
            proposed=p[measure+'_'+model];valid=np.isfinite(proposed)&(proposed>0)&(value>0);log=np.full(len(value),np.nan);log[valid]=np.log(value[valid]/proposed[valid]);logs[model]=log
            records.append(dict(measure=measure,model=model,summary=core.ratio_summary(value,proposed),owner_block_sensitivity=family_summary(np.c_[log,np.abs(log)],groups),
                predictive_coverage=float(covered.mean()) if model=='finite_population' else None,
                predictive_coverage_owner_block=family_summary(covered[:,None].astype(float),groups) if model=='finite_population' else None))
        for model in ['homogeneous2d','owner_adjusted2d']:
            difference=np.abs(logs[model])-np.abs(logs['finite_population'])
            comparisons.append(dict(measure=measure,comparator=model,positive_means_finite_population_lower_error=True,
                paired_owner_block_sensitivity=family_summary(difference[:,None],groups)))
    immutable(c['outcome'],dict(status='complete',case=c,registration=bind(REG),forecasts={s:bind(p) for s,p in r['paths']['forecasts'].items()},sampling=bind(r['paths']['sampling']),
        prediction=prediction,arrays=arrays,records=records,paired_model_comparisons=comparisons,existing_prefix_control_replayed=replayed,
        identity=dict(dataset='openalex-denseon',source_support_rows=support*1000000,fitted_reference_count=cfg['N'],evaluated_reference_count=count,
            sampling_scheme=scheme,reference_coordinates=x['inputs']['reference_coordinates'],selected_reference_ids_sha256=prediction['selected_reference_ids_sha256'],
            anchor_ids=x['matched_anchor_ids'],source_fit=x['inputs']['parent_fit']),
        geometric_radius_diagnostic_only=True,no_new_retrieval_density_v3_tissue_or_purity_measurement=True,source=bind(__file__),core=bind(core.__file__),
        cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R64 radius outcome',c['key'],flush=True)


def summarize():
    validate();r=read(REG);outcomes=[read(c['outcome']) for c in r['cases']];assert len(outcomes)==24
    assert all(o['status']=='complete' and o['registration']==bind(REG) for o in outcomes)
    immutable(r['paths']['summary'],dict(status='complete',registration=bind(REG),outcomes=[bind(c['outcome']) for c in r['cases']],
        all24_registered_cells_complete=True,all_fits_and_original_owners_unchanged=True,protected_roles_opened=False,
        uncertainty=read(INTENT)['uncertainty'],source=bind(__file__),completed_utc=now()))
    print('R64 all24 radius cells complete',flush=True)


def dispatch():
    validate();r=read(REG);no_outcomes(r);paths=r['paths'];forecasts=[Path(p) for p in paths['forecasts'].values()]
    for path in forecasts:
        f=read(path);assert f['status']=='complete' and f['registration']==bind(REG) and f['all_new_subset_outcomes_unopened']
    common=[REG,QUAL,INTENT,Path(paths['sampling']),*forecasts]
    for c in r['cases']:
        job('r64-radius-'+c['key'],[PYTHON,'-m',MODULE+'.rarefaction_radius_scaling','evaluate',c['support'],c['scheme'],c['count']],
            seconds=300,threads=4,memory=8,disk=.01,outputs=[c['outcome']],dependencies=common,priority=55)
    job('r64-radius-summary',[PYTHON,'-m',MODULE+'.rarefaction_radius_scaling','summarize'],seconds=120,threads=1,memory=2,disk=.01,
        outputs=[paths['summary']],dependencies=[*common,*[c['outcome'] for c in r['cases']]],priority=56)
    immutable(paths['dispatched'],dict(status='complete',registration=bind(REG),forecasts=[bind(p) for p in forecasts],outcome_jobs=24,source=bind(__file__),completed_utc=now()))


def admit():
    validate();q=read(QUAL);contexts={str(s):context(s) for s in SUPPORTS};assert contexts==q['contexts'];cfg=configuration();paths,cases=layout(BASE,cfg)
    immutable(REG,dict(status='registered',configuration=cfg,paths=paths,cases=cases,contexts=contexts,source=bind(__file__),core=bind(core.__file__),
        qualification=bind(QUAL),intent=bind(INTENT),registered_utc=now()))
    common=[REG,QUAL,INTENT]
    job('r64-radius-sampling',[PYTHON,'-m',MODULE+'.rarefaction_radius_scaling','sample'],seconds=120,threads=1,memory=3,disk=.06,outputs=[paths['sampling']],dependencies=common,priority=51)
    for support in SUPPORTS:
        job(f'r64-radius-forecast-support{support}m',[PYTHON,'-m',MODULE+'.rarefaction_radius_scaling','forecast',support],seconds=600,threads=4,memory=8,disk=.05,
            outputs=[paths['forecasts'][str(support)]],dependencies=[*common,paths['sampling']],priority=52)
    job('r64-radius-dispatch',[PYTHON,'-m',MODULE+'.rarefaction_radius_scaling','dispatch'],seconds=120,threads=1,memory=2,disk=.01,
        outputs=[paths['dispatched']],dependencies=[*common,*paths['forecasts'].values()],priority=53)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
