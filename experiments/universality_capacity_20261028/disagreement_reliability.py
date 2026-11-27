"""Fixed U7 head-disagreement predictors and source-region calibration diagnostics."""
from .common import *
from .jobs import spec,enqueue
from . import profiles,contrasts,reliability,support_reliability
import numpy as np
import sys,time

REG=ROOT/'registrations/U7-head-disagreement-reliability-v1.json'


def register():
    from experiments.benchmark_20261019 import metrics
    assert not REG.exists()
    files=[__file__,profiles.__file__,contrasts.__file__,reliability.__file__,support_reliability.__file__,metrics.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U7-head-disagreement-reliability-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],parent=bind(support_reliability.REG),
        question='Does disagreement between the already trained small/medium heads flag difficult queries, and how do all these fixed predictors calibrate across source regions?',
        hypothesis='Low overlap between two maps may contain query-risk information beyond either map alone. It may instead reflect harmless geometry changes or shared failures, yielding weak warning utility. Its extra model/search dependency differs from nearest-support lookup.',
        evidence_context='Core development quality, head error overlap and exact-support predictor outcomes were exposed before this continuation. The plan names head disagreement as a U7 indicator. This is exploratory fixed-feature testing, without a fresh confirmation claim or selection of the strongest head pair.',
        roster='Both spaces; all eight full2D A1M/A4M by width1024/2048 cells. Each cell uses the other width at the same support as its fixed peer. Same512calibration-fit,512calibration-check and4096development identities, clean1M references and common targets.',
        feature='1 minus intersection count of the two stable-ID-selected map top15 lists divided by15. Both lists use the original exact FP64 map-distance and deterministic stable-ID cutoff-tie rule. This is an operational list-disagreement feature, not fractional expected neighborhood agreement or a jointly reranked ensemble.',
        predictors='Two fixed Ridge(alpha1) recipes: disagreement alone, and original four features plus disagreement. Fit/standardize only on the original512calibration-fit queries. Reuse original combined and combined-plus-exact-support predictors unchanged as baselines; require profile reproduction. No feature subset, threshold, regularization or head-pair tuning.',
        profiles='All fixed retained-query coverages, full six-budget quality/tails/zero/coverage/severity/inverse profiles and conditional2000family intervals. AUC/Spearman remain descriptive point estimates. Differently retained subsets are not a paired quality-mean contrast.',
        calibration='The regression target is1-B15, not the probability of zero recovery. Keep predictions unclipped and report out-of-[0,1] fractions. Freeze five prediction bins from the512calibration-fit predictions for each predictor. On calibration-check and development report counts, mean prediction/target, MAE and conditional family intervals for signed bias; separately report all64 frozen source regions, with counts but no bias interval below30queries. No calibration correction is fitted from these outcomes.',
        costs='No new GPU inference or source search: reuse saved profiles. Charge new fitting/evaluation CPU. For future use report both serialized model files, two1M2D coordinate tables and one shared stable-ID table as known state components, explicitly excluding two serving indexes, preprocessing and runtime overhead. Separate warm head times do not establish joint per-query latency. No measured fallback or cost-matched ensemble claim.',
        resources=dict(jobs=8,each_seconds=900,threads=2,memory_gib=4,disk_gib=.025,max_cpu_core_hours_with_controllers=6.2,new_gpu_hours=0,new_storage_gib=.21),
        stopping='Any ID/target/list uniqueness/feature/finite or inherited-baseline mismatch stops only the cell. Constant disagreement is a valid weak-information outcome with undefined rank correlation reported. Ordinary caps/deadline apply; no tuning or extension.',promotion='Not assessed.'))
    for ds in ['monet','openalex']:
        for n,w in contrasts.CELLS:
            name=f'{ds}-n{n}-w{w}';peer=2048 if w==1024 else 1024
            deps=[dict(path=str(ROOT/'support-reliability'/(name+'.json')),status='complete'),
                  dict(path=str(contrasts.score_path(ds,n,peer,650874,'clean',1000000)),status='complete'),
                  dict(path=str(ROOT/'data'/ds/'source-regions-v1/complete.json'),status='complete')]
            enqueue(spec('19u-disagreement-reliability-'+name,MODULE+'.disagreement_reliability',['run',ds,n,w],threads=2,memory=4,seconds=900,disk=.025,
                outputs=[ROOT/'reports'/f'disagreement-reliability-{name}-v1.json'],card='U7',experiment='UC-U7-head-disagreement-reliability-v1',registration=REG,sources=files),deps)


def calibration(risk,target,regions,families):
    cuts=np.quantile(risk[:512],[.2,.4,.6,.8]);bins=np.searchsorted(cuts,risk,side='right');out={}
    def summarize(ix):
        r=risk[ix];y=target[ix];value=dict(queries=len(ix),interval_reported=len(ix)>=30)
        if len(ix):value.update(mean_prediction=float(r.mean()),mean_target=float(y.mean()),mae=float(np.mean(np.abs(r-y))),outside_unit_interval_fraction=float(np.mean((r<0)|(r>1))))
        if len(ix)>=30:
            ci=profiles.mean_intervals((r-y)[:,None],families[ix]);value['signed_bias']=dict(mean=float(ci['mean'][0]),ci95_percentile=ci['ci95_percentile'][0])
        return value
    for group,ix in [('calibration_check',np.arange(512,1024)),('dev',np.arange(1024,5120))]:
        out[group]=dict(overall=summarize(ix),prediction_bins={str(b):summarize(ix[bins[ix]==b]) for b in range(5)},
                        source_regions={str(r):summarize(ix[regions[ix]==r]) for r in range(64)})
    return dict(target='1 minus B15 recovery, not zero-recovery probability',predictions_clipped=False,
                calibration_fit_prediction_quintile_cuts=cuts.tolist(),groups=out)


def run(ds,n,w):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019 import metrics
    n,w=int(n),int(w);started=time.monotonic()
    for b in read(REG)['sources']:checked(b)
    name=f'{ds}-n{n}-w{w}';ep=ROOT/'support-reliability'/(name+'.json');exact=read(ep);old=np.load(checked(exact['per_query']))
    peer=2048 if w==1024 else 1024;pp=contrasts.score_path(ds,n,peer,650874,'clean',1000000)
    records,raw=contrasts.loaded([Path(exact['profile']['path']),pp]);own,other=raw;pos=old['query_pack_positions'];ids=old['query_ids'];families=old['families']
    assert bind(exact['profile']['path'])==exact['profile'] and np.array_equal(own['query_ids'][pos],ids)
    assert np.array_equal(own['query_pack_positions'],np.arange(len(own['query_ids'])))
    a=own['map_top15_reference_ids'][pos];b=other['map_top15_reference_ids'][pos]
    assert a.shape==b.shape==(5120,15) and np.all(a>=0) and np.all(b>=0)
    assert np.all(np.diff(np.sort(a,axis=1),axis=1)>0) and np.all(np.diff(np.sort(b,axis=1),axis=1)>0)
    overlap=np.array([len(np.intersect1d(aa,bb))/15 for aa,bb in zip(a,b)]);disagreement=1-overlap
    assert np.all((disagreement>=0)&(disagreement<=1));x=np.c_[old['features'][:,:4],disagreement];assert np.isfinite(x).all()
    base=profiles.subset(own,pos);target=old['truth_risk'];assert np.array_equal(target,1-base['recall'][:,0])
    rp=ROOT/'data'/ds/'source-regions-v1/complete.json';region=read(rp)
    assert region['evaluation']==exact['evaluation']==records[0]['evaluation']==records[1]['evaluation']
    er=read(checked(exact['evaluation']));q=np.load(checked(er['queries']))
    assert np.array_equal(ids,q['ids'][pos]) and np.array_equal(families,q['families'][pos])
    regions=np.load(checked(region['artifacts']))['query_labels'][pos]
    assert regions.shape==(5120,) and np.all((regions>=0)&(regions<64))
    predictions={'existing_combined':old['existing_combined'],'existing_exact_support':old['combined_plus_support']};models={};results={};calibrations={}
    with threadpool_limits(limits=2):
        for key,columns in [('disagreement_only',[4]),('combined_plus_disagreement',[0,1,2,3,4])]:
            mu=x[:512,columns].mean(0);scale=x[:512,columns].std(0);scale[scale==0]=1;z=(x[:,columns]-mu)/scale
            model=Ridge(alpha=1).fit(z[:512],target[:512]);risk=model.predict(z);assert np.isfinite(risk).all();predictions[key]=risk
            models[key]=dict(columns=columns,mean=mu.tolist(),scale=scale.tolist(),coefficient=model.coef_.tolist(),intercept=float(model.intercept_),alpha=1.)
        for key,risk in predictions.items():
            groups={}
            for group,ix in [('calibration_check',np.arange(512,1024)),('dev',np.arange(1024,5120))]:
                zero=base['recall'][ix,0]==0;auc=float(roc_auc_score(zero,risk[ix])) if len(np.unique(zero))==2 else None
                rho=float(spearmanr(risk[ix],target[ix]).statistic) if np.ptp(risk[ix])>0 else float('nan')
                ordered=ix[np.lexsort((ids[ix],risk[ix]))];curve=[]
                for coverage in reliability.COVERAGES:
                    chosen=ordered[:max(1,round(len(ix)*float(coverage)))];sub=profiles.subset(base,chosen);summary=metrics._summary(sub)
                    summary['zero_recovery_fraction']=(sub['recall']==0).mean(0).tolist();summary['recall_uncertainty']=profiles.mean_intervals(sub['recall'],families[chosen])
                    summary['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],matrix_orientation='quantile_by_target',quantiles=np.quantile(sub['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist())
                    curve.append(dict(requested_coverage=float(coverage),actual_coverage=len(chosen)/len(ix),retained_queries=len(chosen),profile=summary))
                groups[group]=dict(queries=len(ix),zero_recovery_auc=auc,risk_spearman=rho if np.isfinite(rho) else None,risk_coverage=curve,
                    random_retention_expected_mean_recall=base['recall'][ix].mean(0).tolist(),random_retention_expected_zero_fraction=(base['recall'][ix]==0).mean(0).tolist())
            results[key]=groups;calibrations[key]=calibration(risk,target,regions,families)
        for key,prior in [('existing_combined','existing_combined'),('existing_exact_support','combined_plus_support')]:
            for group in ['calibration_check','dev']:
                got=results[key][group];expected=exact['results'][prior][group];assert got['zero_recovery_auc']==expected['zero_recovery_auc']
                for aa,bb in zip(got['risk_coverage'],expected['risk_coverage']):
                    assert aa['retained_queries']==bb['retained_queries'] and np.array_equal(aa['profile']['recall_uncertainty']['mean'],bb['profile']['recall_uncertainty']['mean'])
    ap=ROOT/'reports'/f'disagreement-reliability-{name}-v1.npz'
    np.savez_compressed(ap,query_ids=ids,families=families,query_pack_positions=pos,features=x,truth_risk=target,peer_map_top15_overlap=overlap,source_regions=regions,**predictions)
    model_bytes=[]
    for r in records:
        m=r['model'];p=Path(m['path']);assert sha(p)==m['sha256'];model_bytes.append(p.stat().st_size)
    immutable(ROOT/'reports'/f'disagreement-reliability-{name}-v1.json',dict(status='complete',experiment_id='UC-U7-head-disagreement-reliability-v1',registration=bind(REG),dataset=ds,training_n=n,width=w,peer_width=peer,
        exact_predictor=bind(ep),profile_inputs=[exact['profile'],bind(pp)],source_regions=bind(rp),per_query=bind(ap),predictors=models,results=results,calibration=calibrations,
        feature_distribution=dict(quantile_levels=[0,.1,.5,.9,.99,1],dev_disagreement_quantiles=np.quantile(disagreement[1024:],[0,.1,.5,.9,.99,1]).tolist(),constant_on_calibration_fit=bool(np.ptp(disagreement[:512])==0)),
        known_future_state_components=dict(two_serialized_model_bytes=model_bytes,two_clean1M_fp32_coordinate_tables_bytes=2*1000000*2*4,one_shared_int64_reference_id_table_bytes=1000000*8,
            subtotal_bytes=sum(model_bytes)+2*1000000*2*4+1000000*8,excluded='Both serving spatial indexes, preprocessing/PCA state, buffers and runtime overhead; this subtotal is not a measured complete service.'),
        inherited_baseline_predictions_and_profiles_identical=True,validity='Common targets/queries, unique deterministic candidate lists, source regions and inherited baseline reproductions verified.',
        mechanism='Tests predictive information in a fixed peer-map disagreement feature; a shared error or geometric change can remain uninformative.',
        utility='All warning and regional calibration profiles retained. Requires two models and two searches; joint serving latency and fallback remain unmeasured.',promotion='Not assessed; exploratory exposed development.',
        uncertainty='AUC/correlation descriptive; mean-quality and signed-bias intervals conditional on fixed predictors/groups/fits, without calibration-fit, neural-fit, reference-draw or simultaneous coverage.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
