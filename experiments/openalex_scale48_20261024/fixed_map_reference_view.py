"""R58 fixed4M maps, nested evaluation views, and prospective1M downscale check."""
from .common import *
from . import fixed_map_reference_view_core as core
from . import query_window_fusion as parent
from . import density_matched_scaling as matched
from . import density_map,density_shape,source_excess
from . import recall_budget_core as inverse
from . import reference_scaling as scaling
from .global_structure_core import family_summary
from .stage_benchmarks import job
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.truth import array_sha256
from experiments.tile_zoom_round2_20261022.sources import catalog
from .queue_phase_v11 import injected
import multiprocessing as mp
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round58-fixed-map-reference-view-intent-v1.json'
QUAL=ROOT/'reports/fixed-map-reference-view-qualification-v1.json'
MASTER=ROOT/'registrations/round58-fixed-map-reference-view-v1.json'
BASE=ROOT/'reports/fixed-map-reference-view'
FORECAST=BASE/'prospective1m-forecast.json'
READOUT=BASE/'readout.json'
CASES=[(s,n) for s in [2,4] for n in core.COUNTS]
QUERY_COUNT=4096
FITTED_COUNT=4000000
array=parent.inputs.array
save_arrays=parent.save_arrays
metrics=parent.metrics


def case(support,count):
    support,count=int(support),int(count);assert (support,count) in CASES
    key=f'support{support}m-view{count//1000000}m';folder=BASE/key
    return dict(key=key,support=support,count=count,folder=folder,registration=ROOT/'registrations/fixed-map-reference-view'/(key+'.json'),
        scores=folder/'scores.json',density=folder/'density.json',diagnostics=folder/'diagnostics.json')


def context(support):
    support=int(support);x=parent.context(support,FITTED_COUNT);bindings=x['inputs'];ids=array(bindings['ids'])
    references=array(bindings['reference_coordinates']);owners=array(bindings['owner'])[:FITTED_COUNT];lo=array(bindings['lower']);hi=array(bindings['upper'])
    assert ((references>=lo[owners])&(references<hi[owners])).all()
    controls={a:x['global_scores'][a] for a in core.METHODS};truths={};sources={};matched_sources={}
    for n in core.COUNTS:
        path=OLDROOT/'truth/openalex-denseon'/f'projection-{n}'/'truth.json';truth=read(path);review=path.with_name('review.json')
        assert read(review)['status']=='passed' and read(review)['metadata']==bind(path)
        assert truth['reference_count']==n and truth['query_ids_sha256']==array_sha256(np.asarray(ids[FITTED_COUNT:],np.int64))
        assert truth['reference_ids_set_sha256']==array_sha256(np.sort(np.asarray(ids[:n],np.int64)))
        truths[str(n)]=dict(metadata=bind(path),review=bind(review))
        source=ROOT/'data/density/openalex-denseon'/f'proj_8m-prefix{n}'/'complete.json'
        matched_source=matched.WORK/str(n)/'source.json'
        assert read(source)['reference_count']==read(matched_source)['reference_count']==n
        sources[str(n)]=bind(source);matched_sources[str(n)]=bind(matched_source)
    mr=read(matched.REG);anchors=array(mr['anchor_rows']);np.testing.assert_array_equal(ids[anchors],array(mr['anchor_ids']))
    for a,b in controls.items():
        d=read(b['path']);assert d['reference_count']==FITTED_COUNT and d['identity']['fit']==bindings['parent_fit']
        assert d['reference_coordinates']==[bindings['reference_coordinates']] and d['query_coordinates']==[x['placements'][a]]
    return dict(inputs=bindings,placements={a:x['placements'][a] for a in core.METHODS},controls=controls,truths=truths,
        source_density=sources,matched_sources=matched_sources,matched_anchor_rows=mr['anchor_rows'],matched_anchor_ids=mr['anchor_ids'],
        fitted_reference_count=FITTED_COUNT,source_support_rows=support*1000000)


def numerical_sources():
    from experiments.metrics import density_v3
    return list(dict.fromkeys([Path(m.__file__) for m in [core,parent,parent.inputs,parent.metrics,parent.core,inverse,matched,density_map,density_shape,source_excess,scaling]]+[
        Path(__file__).with_name(n+'.py') for n in ['global_structure_core','public_source','queue_phase_v11']]+[REPO/'experiments/metrics/density_v3.py']))


def validate():
    parent.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['producer']==bind(__file__) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():assert read(MASTER)['qualification']==bind(QUAL) and read(MASTER)['source']==bind(__file__)


def validated_case(support,count):
    validate();c=case(support,count);reg=read(c['registration']);assert reg['master']==bind(MASTER) and reg['context']==read(MASTER)['contexts'][str(c['support'])]
    if c['count']==1000000:
        assert read(FORECAST)['registration']==bind(MASTER) and read(FORECAST)['new1m_outcomes_existed_before_forecast'] is False
    return c,reg


def reuse_controls(support,count):
    c,r=validated_case(support,count);assert c['count']==FITTED_COUNT
    for b in r['context']['controls'].values():assert bind(b['path'])==b
    immutable(c['scores'],dict(status='complete',registration=bind(c['registration']),scores=r['context']['controls'],all_four_million_controls_reused_by_binding=True,
        fitted_reference_count=FITTED_COUNT,evaluated_reference_count=c['count'],source=bind(__file__),completed_utc=now()))


def worker_init(config,truth_positions,offsets,weights):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    global WORK
    n=config['count'];x=config['context'];ids=np.load(x['inputs']['ids']['path'],mmap_mode='r')
    WORK=dict(refs=np.load(x['inputs']['reference_coordinates']['path'],mmap_mode='r')[:n],ids=ids[:n],qi=ids[config['fitted_count']:],
        positions=np.arange(n,dtype=np.int64),queries={a:np.load(b['path'],mmap_mode='r') for a,b in x['placements'].items()},truth_positions=truth_positions,offsets=offsets,weights=weights)


def score_rows(rows):
    w=WORK;out=[]
    for row in rows:
        start,end=w['offsets'][row:row+2];values={};times={}
        for arm in core.METHODS:
            wall=time.perf_counter();cpu=time.process_time()
            values[arm]=core.score(w['queries'][arm][row],w['refs'],w['positions'],w['ids'],w['truth_positions'][start:end],w['weights'][start:end],int(w['qi'][row]))
            times[arm]=(time.process_time()-cpu,time.perf_counter()-wall)
        out.append((int(row),values,times))
    return out


def score(support,count):
    c,r=validated_case(support,count);x=r['context'];n=c['count'];start=time.monotonic();assert n<FITTED_COUNT
    tp=x['truths'][str(n)]['metadata'];metadata,ta=_load_truth_panel(Path(tp['path']).parent);truth={**metadata,**ta}
    ids=array(x['inputs']['ids']);ri,qi=ids[:n],ids[FITTED_COUNT:];assert len(qi)==QUERY_COUNT
    offsets,tids,weights=metrics._validate_truth(truth,qi,ri);order=np.argsort(ri,kind='stable');positions=order[np.searchsorted(ri[order],tids)]
    sample=core.score(np.zeros(2),np.c_[np.arange(64),np.zeros(64)],np.arange(64),np.arange(64),np.arange(15),np.ones(15),999)
    keys=[k for k in sample if k not in ['rank_strictly_closer','rank_tie_count']]
    values={a:{k:np.empty((len(qi),*np.shape(sample[k])),dtype=np.asarray(sample[k]).dtype) for k in keys} for a in core.METHODS}
    times={a:np.empty((len(qi),2)) for a in core.METHODS}
    for v in values.values():v.update(truth_offsets=offsets,truth_ids=tids,truth_weights=weights,rank_strictly_closer=np.empty(len(tids),np.int64),rank_tie_count=np.empty(len(tids),np.int64))
    seen=np.zeros(len(qi),bool);config=dict(count=n,fitted_count=FITTED_COUNT,context=x)
    with mp.get_context('spawn').Pool(4,initializer=worker_init,initargs=(config,positions,offsets,weights)) as pool:
        for rows in pool.imap_unordered(score_rows,[range(i,min(i+8,len(qi))) for i in range(0,len(qi),8)]):
            for row,arms,work in rows:
                assert not seen[row];seen[row]=True;a,b=offsets[row:row+2]
                for arm,v in arms.items():
                    for k in keys:values[arm][k][row]=v[k]
                    for k in ['rank_strictly_closer','rank_tie_count']:values[arm][k][a:b]=v[k]
                    times[arm][row]=work[arm]
    assert seen.all();records={};work={}
    for arm,v in values.items():
        np.testing.assert_allclose(inverse.recall_at(v,v['requested_budget']),v['recall'],rtol=0,atol=2e-15)
        np.testing.assert_array_equal(v['coverage'],np.ones(len(qi)));np.testing.assert_array_equal(v['eligible_reference_count'],np.full(len(qi),n))
        v['map_top15_reference_ids']=ri[v['map_top15_reference_positions']]
        control=read(x['controls'][arm]['path']);identity=dict(control['identity'],reference_panel=f'projection-{n}',reference_ids_set_sha256=array_sha256(np.sort(ri)),truth=tp,
            condition='fixed4m_map_nested_reference_view',training_rows=FITTED_COUNT,fitted_reference_count=FITTED_COUNT,evaluated_reference_count=n,
            training_rows_field_semantics='Original4M fitted references; evaluated prefix size is separately recorded.')
        folder=c['folder']/arm;path=folder/'summary.json';arrays=save_arrays(folder,v)
        immutable(path,dict(status='complete',identity=identity,arrays=arrays,global_recall=v['recall'].mean(0).tolist(),
            query_quantiles=np.quantile(v['recall'],[0,.05,.5,.95,1],axis=0).tolist(),zero_fraction=(v['recall']==0).mean(0).tolist(),
            query_count=len(qi),reference_count=n,fitted_reference_count=FITTED_COUNT,registration=bind(c['registration']),
            reference_coordinates=[x['inputs']['reference_coordinates']],query_coordinates=[x['placements'][arm]],reference_coordinate_slice=[0,n],
            original_control=x['controls'][arm],original_owner_and_query_positions_unchanged=True,global_eligibility=True,coverage_equals_one=True,
            full_population_budget_denominator=n,query_interactions=False,all_evaluated_queries_fitted=False,protected_roles_opened=False,source=bind(__file__),completed_utc=now()))
        records[arm]=bind(path);t=times[arm];work[arm]=dict(cpu_seconds=float(t[:,0].sum()),worker_wall_seconds=float(t[:,1].sum()),arrays=save_arrays(folder/'work',dict(cpu_seconds=t[:,0],wall_seconds=t[:,1])))
    immutable(c['scores'],dict(status='complete',registration=bind(c['registration']),scores=records,ordering_and_scoring_work=work,
        fitted_reference_count=FITTED_COUNT,evaluated_reference_count=n,source=bind(__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R58 fixed-map view scores',c['key'],{a:values[a]['recall'].mean(0).tolist() for a in core.METHODS},flush=True)


def density(support,count):
    c,r=validated_case(support,count);x=r['context'];n=c['count'];start=time.monotonic();cpu=time.process_time()
    coords=array(x['inputs']['reference_coordinates']);xy=coords[:n]
    source_path=x['source_density'][str(n)]['path'];source=read(source_path);ids=array(source['ids']);hd=array(source['radii'])
    results={}
    for eps in [0.,.0001,.001,.01]:
        try:results[str(eps)]=density_map.density_v3(xy,(ids,hd),anchor_seed=42,n_anchors=8000,eps_hd=eps,threads=4,leave_one_out=eps==.001)
        except density_map.DensityV3Error as error:results[str(eps)]=dict(status='undefined',reason=str(error))
    ld=density_map.low_d_radii(xy,ids,k=15,threads=4);shape=density_shape.radius_shape(hd,ld);geometry=density_shape.geometry(xy,ids,hd,ld,threads=4)
    anchors=array(x['matched_anchor_rows']);detail=core.neighbors(xy,anchors,workers=4);shared=read(x['matched_sources'][str(n)]['path'])
    np.testing.assert_array_equal(array(shared['anchor_rows']),anchors)
    saved=save_arrays(c['folder']/'density',dict(map_radii=ld,**detail));dimension=[]
    for j,k in enumerate(core.KS):
        defined=detail['local_dimension_defined'][:,j];v=detail['local_dimension'][defined,j]
        dimension.append(dict(k=k,defined=int(defined.sum()),undefined=int((~defined).sum()),quantiles=np.quantile(v,[0,.05,.5,.95,1]).tolist() if len(v) else None))
    immutable(c['density'],dict(status='complete',registration=bind(c['registration']),reference_count=n,fitted_reference_count=FITTED_COUNT,
        coordinates=x['inputs']['reference_coordinates'],coordinate_slice=[0,n],source_density=x['source_density'][str(n)],matched_source=x['matched_sources'][str(n)],
        matched_anchor_rows=x['matched_anchor_rows'],matched_anchor_ids=x['matched_anchor_ids'],arrays=saved,density=results,radius_shape=shape,geometry=geometry,
        local_dimension=dimension,local_dimension_interpretation='Diagnostic of this mapped-coordinate neighborhood; no source-manifold dimension or quality claim.',
        subset_tissue_and_region_purity_inherited=False,source=bind(__file__),cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R58 view density and geometry',c['key'],flush=True)


def diagnostics(support,count):
    c,r=validated_case(support,count);index=read(c['scores']);records=[]
    groups=array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups']);meta=catalog()['openalex-denseon'];cohorts={k:array(v['labels']).astype(str) for k,v in meta['cohorts'].items() if k!='year_raw'}
    baseline=None
    for arm in core.METHODS:
        score=read(index['scores'][arm]['path']);a={k:array(v) for k,v in score['arrays'].items()};v=inverse.inverse(a)
        out=c['folder']/'diagnostics'/arm;out.mkdir(parents=True,exist_ok=True);excess_path=out/'source-excess.json'
        source_excess.run(index['scores'][arm]['path'],excess_path);excess=read(excess_path)
        if baseline is None:baseline=a['recall']
        tails=[]
        for field,labels in cohorts.items():
            for label in np.unique(labels):
                take=labels==label;tails.append(dict(field=field,label=str(label),queries=int(take.sum()),families=len(np.unique(groups[take])),means=a['recall'][take].mean(0).tolist(),zero_fraction=(a['recall'][take]==0).mean(0).tolist(),inverse_attainable=v['attainable'][take].mean(0).tolist()))
        records.append(dict(arm=arm,score=index['scores'][arm],inverse=inverse.describe(v),inverse_arrays=save_arrays(out/'inverse',{k:v[k] for k in ['budgets','fractions','attainable']}),
            source_excess=bind(excess_path),paired_vs_fourstart=family_summary(a['recall']-baseline,groups),cohorts=tails,
            query_quantiles=np.quantile(a['recall'],[0,.05,.5,.95,1],axis=0).tolist(),zero_fraction=(a['recall']==0).mean(0).tolist()))
    immutable(c['diagnostics'],dict(status='complete',registration=bind(c['registration']),scores=bind(c['scores']),records=records,source=bind(__file__),completed_utc=now()))
    print('R58 view diagnostics',c['key'],flush=True)


def assert_unopened():
    for support in [2,4]:
        c=case(support,1000000)
        assert not c['folder'].exists(), 'Any partial1M outcome directory blocks a prospective claim'
        assert not c['scores'].exists() and not c['density'].exists() and not c['diagnostics'].exists()
        assert not any((c['folder']/a/'summary.json').exists() for a in core.METHODS)


def forecast():
    validate();assert_unopened();groups=array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups']);records=[];radii=[]
    for support in [2,4]:
        cases=[case(support,n) for n in [2000000,4000000]];indices=[read(c['scores']) for c in cases]
        for arm in core.METHODS:
            data=[array(read(i['scores'][arm]['path'])['arrays']['recall']) for i in indices];means=np.stack([v.mean(0) for v in data]);models=core.forecast_values(*means)
            draws=scaling.draws(np.stack(data),groups);boot=core.forecast_values(draws[:,0],draws[:,1])
            arrays=save_arrays(BASE/'forecast'/f'support{support}m'/arm,models)
            intervals={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in boot.items() if k!='power_defined' and np.isfinite(v).all()}
            records.append(dict(support=support,arm=arm,means=means.tolist(),sources=[i['scores'][arm] for i in indices],arrays=arrays,bootstrap_ci95=intervals))
        ds=[read(c['density']) for c in cases];radius=[array(d['arrays']['radius15']) for d in ds]
        radii.append(dict(support=support,sources=[bind(c['density']) for c in cases],arrays=save_arrays(BASE/'forecast'/f'support{support}m'/'radii',core.radius_predictions(*radius))))
    assert_unopened()
    immutable(FORECAST,dict(status='complete',registration=bind(MASTER),counts=[2000000,4000000],forecast_count=1000000,records=records,radii=radii,
        new1m_outcomes_existed_before_forecast=False,source=bind(__file__),interpretation=read(INTENT)['retrieval_forecasts'],completed_utc=now()))
    print('R58 prospective1M forecast frozen before new1M outcomes',flush=True)


def nullable(values):
    v=np.asarray(values)
    if v.ndim==0:return float(v) if np.isfinite(v) else None
    return [nullable(row) for row in v]


def intervals(values):
    values=np.asarray(values,np.float64);out=[]
    for column in values.T:
        finite=column[np.isfinite(column)];out.append(dict(finite_draws=len(finite),ci95=np.quantile(finite,[.025,.975]).tolist() if len(finite) else None))
    return out


def readout():
    validate();f=read(FORECAST);groups=array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups']);records=[];rad=[]
    for support in [2,4]:
        cases=[case(support,n) for n in core.COUNTS];indices=[read(c['scores']) for c in cases]
        assert read(cases[0]['scores'])['completed_utc']>f['completed_utc'] and read(cases[0]['density'])['completed_utc']>f['completed_utc']
        for arm in core.METHODS:
            arrays=[array(read(i['scores'][arm]['path'])['arrays']['recall']) for i in indices];values=np.stack(arrays);means=values.mean(1);bs=scaling.draws(values,groups)
            pred=next(v for v in f['records'] if v['support']==support and v['arm']==arm);models=core.forecast_values(means[1],means[2]);boots=core.forecast_values(bs[:,1],bs[:,2]);errors={}
            for kind in ['no_change','linear_bounded','power_bounded']:
                frozen=array(pred['arrays'][kind]);np.testing.assert_array_equal(frozen,models[kind]);delta=bs[:,0]-boots[kind]
                errors[kind]=dict(prediction=nullable(frozen),observed_minus_predicted=nullable(means[0]-frozen),paired_intervals=intervals(delta))
            records.append(dict(support=support,arm=arm,counts=core.COUNTS,means=means.tolist(),sources=[i['scores'][arm] for i in indices],forecast_errors=errors,
                adjacent_changes=[family_summary(arrays[j+1]-arrays[j],groups) for j in range(2)]))
        density_records=[read(c['density']) for c in cases];rr=[array(d['arrays']['radius15']) for d in density_records];pred=next(v for v in f['radii'] if v['support']==support)
        errors={}
        for kind in ['poisson2d','power']:
            expected=array(pred['arrays'][kind]);good=np.isfinite(expected)&(expected>0)&(rr[0]>0);ratio=rr[0][good]/expected[good]
            errors[kind]=dict(defined=int(good.sum()),undefined=int((~good).sum()),observed_over_prediction_quantiles=np.quantile(ratio,[0,.05,.5,.95,1]).tolist() if len(ratio) else None)
        rad.append(dict(support=support,forecast_errors=errors,radius15_quantiles=[np.quantile(v,[0,.05,.5,.95,1]).tolist() for v in rr],monotone_with_population=bool((np.diff(np.stack(rr),axis=0)<=1e-14).all())))
    hd=np.stack([array(read(matched.WORK/str(n)/'source.json')['radii']) for n in core.COUNTS]);ld=np.stack([[array(read(case(s,n)['density'])['arrays']['mean15']) for n in core.COUNTS] for s in [2,4]])
    correlation=[]
    for eps in [0.,.0001,.001,.01]:
        result=matched.paired_correlations(hd,ld,eps)
        result['support4m_minus_support2m']=result.pop('occupancy_minus_cold',None);result['support_contrast_bootstrap']=result.pop('occupancy_minus_cold_bootstrap',None);correlation.append(result)
    immutable(READOUT,dict(status='complete',registration=bind(MASTER),forecast=bind(FORECAST),records=records,radius_scaling=rad,
        matched_source_density_correlations=correlation,protected_roles_opened=False,source=bind(__file__),completed_utc=now()))
    print('R58 fixed-map scaling readout complete',flush=True)


def stage(support,count):
    validate();c=case(support,count);master=read(MASTER);x=master['contexts'][str(c['support'])]
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),context=x,source=bind(__file__),registered_utc=master['registered_utc']))
    common=[MASTER,QUAL,INTENT,c['registration']]+([FORECAST] if c['count']==1000000 else [])
    action='reuse_controls' if c['count']==FITTED_COUNT else 'score';prefix='r58-'+c['key']
    job(prefix+'-'+action,[PYTHON,'-m',MODULE+'.fixed_map_reference_view',action,support,count],seconds=120 if action=='reuse_controls' else 1800,
        threads=1 if action=='reuse_controls' else 4,memory=3 if action=='reuse_controls' else 8,disk=.06,outputs=[c['scores']],dependencies=common,priority=40)
    job(prefix+'-density',[PYTHON,'-m',MODULE+'.fixed_map_reference_view','density',support,count],seconds=600,threads=4,memory=8,disk=.02,
        outputs=[c['density']],dependencies=common,priority=41)
    job(prefix+'-diagnostics',[PYTHON,'-m',MODULE+'.fixed_map_reference_view','diagnostics',support,count],seconds=600,threads=2,memory=4,disk=.03,
        outputs=[c['diagnostics']],dependencies=[*common,c['scores']],priority=42)


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),contexts=q['contexts'],bound_sources=q['bound_sources'],registered_utc=now()))
    for support,count in CASES:stage(support,count)
    deps=[case(s,n)[k] for s in [2,4] for n in [2000000,4000000] for k in ['scores','density']]
    job('r58-forecast1m',[PYTHON,'-m',MODULE+'.fixed_map_reference_view','forecast'],seconds=300,threads=2,memory=4,disk=.02,outputs=[FORECAST],dependencies=[MASTER,QUAL,*deps],priority=39)
    deps=[case(s,n)[k] for s,n in CASES for k in ['scores','density','diagnostics']]
    job('r58-readout',[PYTHON,'-m',MODULE+'.fixed_map_reference_view','readout'],seconds=600,threads=2,memory=4,disk=.03,outputs=[READOUT],dependencies=[MASTER,QUAL,FORECAST,*deps],priority=43)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
