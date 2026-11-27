"""Frozen U7 substitution: reuse the qualified native baseline's source search."""
from .common import *
from .jobs import spec, enqueue
from . import sources, support_distance, support_reliability, reliability, profiles
import numpy as np
import sys, time

REG=ROOT/'registrations/U7-approx-support-reliability-v1.json'


def inputs():
    from experiments.benchmark_20261019 import metrics
    return [__file__,sources.__file__,support_distance.__file__,support_reliability.__file__,
            reliability.__file__,profiles.__file__,metrics.__file__]


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U7-approx-support-reliability-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs()],parent=bind(support_reliability.REG),
        source_search=bind(ROOT/'registrations/U1-native-search-ram-v2.json'),
        question='Does the useful exact-support-distance warning survive substitution by the already planned approximate source search, and what source state and numerical arithmetic does that require?',
        hypothesis='Approximate training-support distance may retain the predictive information of the exact oracle. Candidate misses and FP32 similarity arithmetic are distinct possible causes of disagreement.',
        evidence_context='All exact-distance reliability development results are already exposed. Native source-search outcomes are not available at registration. This is an exploratory fixed substitution, with no new search parameter, model or predictor tuning.',
        roster='Both spaces, A1M models at widths1024/2048 and checkpoint650874, clean1M retrieval. The native index contains A1M only; do not claim substitution for the four A4M models. Same1024 calibration and4096 development queries and stable family roles as the exact predecessor.',
        features={'ann_reported':'log(max(1-clip(max(saved FP32 source similarities),-1,1),1e-12))',
                  'ann_fp64_reranked':'log(max(min(FP64 rowwise cosine distance over the returned15 source candidates on qualified canonical FP32 vectors),1e-12))'},
        controls='The qualified native search must pass its unchanged calibration/reference recall and full-index reload gates. Verify its evaluation/roles/source reader against the exact-distance scan. Candidate positions are unique/in-range and stable-ID nonself. Recompute each returned candidate distance, require it not to beat the exhaustive oracle by more than its inherited1e-12 arithmetic tolerance, and report exact stable-minimum-ID inclusion separately from distance-within-tolerance. FP32 clamping is explicit.',
        recipe='Use the original four features plus exactly one approximate log-distance feature. Standardize on the original512 calibration-fit queries and fit Ridge(alpha1) to1-B15. The next512 remain calibration check; all4096dev queries are reported. Refit the fixed recipe for each declared numerical feature; this is not plug-in transport of exact-model coefficients. Reuse existing exact-distance and original combined predictions as frozen baselines and require baseline profile reproduction.',
        evaluation='Every predictor, both spaces and both widths: fixed10/25/50/75/90/100percent risk/coverage profiles, all six budgets, tails, zero fractions, coverage, severity and inverse requirements. AUC/Spearman and AUC differences are descriptive fixed-predictor point estimates, without significance or fit-variance claims. Conditional2000family intervals for retained-subset mean quality remain separate; differently selected subsets are not a paired mean contrast.',
        costs='Reuse the already admitted A1M native source-search arrays and exact-distance scan, without a new GPU search/index. Report inherited index build/query stage time and full serialized index bytes including source vectors. Charge new canonical candidate gathers, FP64 reranking, fitting and evaluation. Offline batch query timing, amortized averages and RAM reload do not establish single-request/cold latency or a measured fallback. The index must be rebuilt for a future service.',
        resources=dict(new_gpu_hours=0,feature_jobs=2,feature_seconds=1200,feature_threads=4,feature_memory_gib=6,feature_disk_gib=.02,
                       predictor_jobs=4,predictor_seconds=900,predictor_threads=2,predictor_memory_gib=4,predictor_disk_gib=.025,
                       max_cpu_core_hours_including_controllers=6.5,max_new_storage_gib=.15),
        stopping='Missing/failed native search gates only this continuation. Any source/role/identity/finite/distance lower-bound or inherited-baseline mismatch stops the affected stage. No retuning, confirmation exposure, paid resources, cap increase or deadline extension. Four-million support and actual fallback remain unresolved.',
        promotion='Not assessed. Exploratory prediction utility does not establish a cheap serving path.'))
    for ds in ['monet','openalex']:
        enqueue(spec('19p-approx-support-feature-'+ds,MODULE+'.approx_support_reliability',['feature',ds],threads=4,memory=6,seconds=1200,disk=.02,
            outputs=[ROOT/'reports'/f'approx-support-feature-{ds}-v1.json'],card='U7',experiment='UC-U7-approx-support-reliability-v1',registration=REG,sources=inputs()),
            [dict(path=str(ROOT/'data'/ds/'native-insertion-v1/search.json'),status='complete'),dict(path=str(ROOT/'reports'/f'support-distance-{ds}-v1.json'),status='complete')])
        for w in [1024,2048]:
            name=f'{ds}-n1000000-w{w}'
            enqueue(spec('19q-approx-support-reliability-'+name,MODULE+'.approx_support_reliability',['predict',ds,w],threads=2,memory=4,seconds=900,disk=.025,
                outputs=[ROOT/'reports'/f'approx-support-reliability-{name}-v1.json'],card='U7',experiment='UC-U7-approx-support-reliability-v1',registration=REG,sources=inputs()),
                [dict(path=str(ROOT/'reports'/f'approx-support-feature-{ds}-v1.json'),status='complete'),dict(path=str(ROOT/'support-reliability'/(name+'.json')),status='complete')])


def feature(ds):
    from threadpoolctl import threadpool_limits
    from scipy.stats import spearmanr
    started=time.monotonic()
    for b in read(REG)['sources']:checked(b)
    sp=ROOT/'data'/ds/'native-insertion-v1/search.json';search=read(sp);assert search['status']=='complete'
    dp=ROOT/'reports'/f'support-distance-{ds}-v1.json';exact=read(dp);a=np.load(checked(exact['arrays']))
    erp,qp,pos=support_distance.query_pack(ds);assert search['evaluation']==bind(erp)==exact['evaluation']
    source=sources.Source(ds);role=source.role('train_A_1000000')
    assert search['roles']==bind(source.role_path)==exact['roles']
    canonical=search['canonical_support'];assert canonical['role']=='train_A_1000000' and canonical['rows']==1000000
    assert canonical['role_manifest']==bind(source.role_path) and canonical['reader']==bind(sources.__file__)
    assert search['calibration_exact_audit']['mean_recall_at_15']>=.95 and search['calibration_exact_audit']['p10_recall_at_15']>=.90
    assert search['reference_exact_audit']['mean_recall_at_15']>=.95 and search['reference_exact_audit']['p10_recall_at_15']>=.90
    retirement=read(checked(search['index_retirement']));assert retirement['query_indices_similarities_bit_exact']
    assert np.array_equal(pos,a['query_pack_positions']) and np.array_equal(qp['ids'][pos],a['query_ids']) and np.array_equal(qp['families'][pos],a['families'])
    nearest=np.load(checked(search['arrays']['queries.nearest']))[pos];similarity=np.load(checked(search['arrays']['queries.cosine']))[pos]
    assert nearest.shape==similarity.shape==(5120,15) and nearest.dtype.kind in 'iu'
    assert np.all((nearest>=0)&(nearest<len(role))) and np.isfinite(similarity).all()
    assert np.all(np.diff(np.sort(nearest,axis=1),axis=1)>0)
    ids=role.ids[nearest];assert not np.any(ids==a['query_ids'][:,None])
    assert np.min(similarity)>=-1-1e-5 and np.max(similarity)<=1+1e-5
    raw=1-np.clip(similarity.max(1).astype(np.float64),-1,1)
    with threadpool_limits(limits=4):
        start=time.monotonic();unique,inv=np.unique(nearest,return_inverse=True);x=role[unique].astype(np.float64);gather_seconds=time.monotonic()-start
        lookup=inv.reshape(nearest.shape);q=qp['vectors'][pos].astype(np.float64);dist=np.empty(nearest.shape,np.float64);start=time.monotonic()
        for i in range(len(pos)):
            xx=x[lookup[i]];dist[i]=1-np.clip(np.sum(xx*q[i],axis=1)/(np.linalg.norm(xx,axis=1)*np.linalg.norm(q[i])),-1,1)
        rerank_seconds=time.monotonic()-start
    refined=dist.min(1);j=exact['support_sizes'].index(1000000);oracle=a['nearest_distance'][:,j];oracle_id=a['nearest_ids'][:,j]
    difference=refined-oracle;assert np.min(difference)>=-1e-12,'Approximate candidates beat exhaustive support-distance oracle beyond its arithmetic tolerance'
    hit=np.any(ids==oracle_id[:,None],axis=1);near=np.abs(difference)<=1e-12
    assert np.all(near[hit]),'Exact oracle ID present but rowwise candidate distance does not reproduce it'
    results={}
    for group,ix in [('calibration_fit',np.arange(512)),('calibration_check',np.arange(512,1024)),('dev',np.arange(1024,5120))]:
        results[group]=dict(queries=len(ix),stable_minimum_nearest_id_in_returned15_fraction=float(hit[ix].mean()),
            nearest_distance_within_1e_minus_12_fraction=float(near[ix].mean()),quantile_levels=[0,.1,.5,.9,.95,.99,1],
            ann_fp64_minus_exact_quantiles=np.quantile(difference[ix],[0,.1,.5,.9,.95,.99,1]).tolist(),
            reported_minus_reranked_quantiles=np.quantile((raw-refined)[ix],[0,.1,.5,.9,.95,.99,1]).tolist(),
            reported_distance_rank_correlation=float(spearmanr(raw[ix],oracle[ix]).statistic),
            reranked_distance_rank_correlation=float(spearmanr(refined[ix],oracle[ix]).statistic))
    out=ROOT/'reports'/f'approx-support-feature-{ds}-v1.npz'
    np.savez_compressed(out,query_ids=a['query_ids'],families=a['families'],query_pack_positions=pos,
        ann_reported_distance=raw,ann_fp64_reranked_distance=refined,exact_distance=oracle,
        exact_id_in_returned15=hit,distance_matches_within_1e_minus_12=near,returned_support_ids=ids)
    immutable(ROOT/'reports'/f'approx-support-feature-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,
        search=bind(sp),exact_distances=bind(dp),evaluation=bind(erp),roles=bind(source.role_path),arrays=bind(out),groups=results,
        selected_source_rows=len(unique),candidate_gather_seconds=gather_seconds,fp64_rerank_seconds=rerank_seconds,
        inherited_search_cost=dict(source_index_build_seconds=search['source_index_build_seconds'],
            all_query_pack_search_seconds=search['query_search_seconds'],query_pack_rows=len(qp['ids']),
            full_index_including_vectors_bytes=search['full_serialized_serving_index_bytes'],search_stage_seconds=search['elapsed_seconds']),
        numerical_scope='Reported FP32 GPU similarity and FP64 reranking of the returned15 are separate recipes. Candidate15 came from the unchanged128-candidate native search. The1e-12 distance comparison is the inherited arithmetic-witness tolerance, not exact mathematical equality.',
        validity='Inherited search/reload gates and exact role/ID/candidate/oracle-distance checks passed.',
        cost_scope='Reuses already charged offline search. Batch query time is not single-query or cold latency. No fresh index or serving fallback is created.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    source.close()


def predict(ds,w):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019 import metrics
    w=int(w);started=time.monotonic()
    for b in read(REG)['sources']:checked(b)
    name=f'{ds}-n1000000-w{w}';ep=ROOT/'support-reliability'/(name+'.json');exact=read(ep);old=np.load(checked(exact['per_query']))
    fp=ROOT/'reports'/f'approx-support-feature-{ds}-v1.json';feature=read(fp);a=np.load(checked(feature['arrays']))
    for key in ['query_ids','families','query_pack_positions']:assert np.array_equal(old[key],a[key])
    assert np.array_equal(old['features'][:,4],np.log(np.maximum(a['exact_distance'],1e-12)))
    profile=read(checked(exact['profile']));arrays=dict(np.load(checked(profile['per_query'])));pos=a['query_pack_positions'];base=profiles.subset(arrays,pos)
    assert np.array_equal(arrays['query_ids'][pos],a['query_ids']) and np.array_equal(old['truth_risk'],1-base['recall'][:,0])
    target=old['truth_risk'];ids=a['query_ids'];families=a['families'];fit=np.arange(512);check=np.arange(512,1024);dev=np.arange(1024,5120)
    predictions={'existing_combined':old['existing_combined'],'existing_exact':old['combined_plus_support']};models={};results={};features={}
    with threadpool_limits(limits=2):
        for key in ['ann_reported','ann_fp64_reranked']:
            x=np.c_[old['features'][:,:4],np.log(np.maximum(a[key+'_distance'],1e-12))];assert np.isfinite(x).all()
            mu=x[fit].mean(0);scale=x[fit].std(0);scale[scale==0]=1;z=(x-mu)/scale
            model=Ridge(alpha=1).fit(z[fit],target[fit]);risk=model.predict(z);assert np.isfinite(risk).all()
            predictions[key]=risk;features[key]=x;models[key]=dict(mean=mu.tolist(),scale=scale.tolist(),coefficient=model.coef_.tolist(),intercept=float(model.intercept_),alpha=1.)
        for key,risk in predictions.items():
            groups={}
            for group,ix in [('calibration_check',check),('dev',dev)]:
                zero=base['recall'][ix,0]==0;auc=float(roc_auc_score(zero,risk[ix])) if len(np.unique(zero))==2 else None
                rho=float(spearmanr(risk[ix],target[ix]).statistic);ordered=ix[np.lexsort((ids[ix],risk[ix]))];curve=[]
                for coverage in reliability.COVERAGES:
                    chosen=ordered[:max(1,round(len(ix)*float(coverage)))];sub=profiles.subset(base,chosen);summary=metrics._summary(sub)
                    summary['zero_recovery_fraction']=(sub['recall']==0).mean(0).tolist();summary['recall_uncertainty']=profiles.mean_intervals(sub['recall'],families[chosen])
                    summary['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],matrix_orientation='quantile_by_target',quantiles=np.quantile(sub['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist())
                    curve.append(dict(requested_coverage=float(coverage),actual_coverage=len(chosen)/len(ix),retained_queries=len(chosen),profile=summary))
                groups[group]=dict(queries=len(ix),zero_recovery_auc=auc,risk_spearman=rho if np.isfinite(rho) else None,risk_coverage=curve,
                    random_retention_expected_mean_recall=base['recall'][ix].mean(0).tolist(),random_retention_expected_zero_fraction=(base['recall'][ix]==0).mean(0).tolist())
            results[key]=groups
        for key,prior in [('existing_combined','existing_combined'),('existing_exact','combined_plus_support')]:
            for group in ['calibration_check','dev']:
                got=results[key][group];expected=exact['results'][prior][group]
                assert got['zero_recovery_auc']==expected['zero_recovery_auc']
                for aa,bb in zip(got['risk_coverage'],expected['risk_coverage']):
                    assert aa['retained_queries']==bb['retained_queries']
                    assert np.array_equal(aa['profile']['recall_uncertainty']['mean'],bb['profile']['recall_uncertainty']['mean'])
    ap=ROOT/'reports'/f'approx-support-reliability-{name}-v1.npz'
    np.savez_compressed(ap,query_ids=ids,families=families,query_pack_positions=pos,truth_risk=target,
        **predictions,**{k+'_features':v for k,v in features.items()})
    immutable(ROOT/'reports'/f'approx-support-reliability-{name}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,training_n=1000000,width=w,
        parent_exact_predictor=bind(ep),approximate_features=bind(fp),profile=exact['profile'],per_query=bind(ap),predictors=models,results=results,
        role_counts=dict(calibration_fit=512,calibration_check=512,development=4096),inherited_baseline_predictions_and_profiles_identical=True,
        validity='Exact role/ID/target/feature alignment and both inherited baseline reproductions passed. New predictors fit only the original512 calibration labels.',
        mechanism='Fixed numerical substitution and fixed-recipe recalibration; not coefficient transport or a causal coverage intervention.',
        utility='All risk/coverage profiles retained with the full source-index dependency and batch/offline cost scope. No measured fallback or cold service.',
        uncertainty='AUC and rank correlations are descriptive; retained-subset query-family intervals condition on fixed predictors/models/populations, without fit or simultaneous coverage.',
        promotion='Not assessed; exploratory continuation after exact-feature development exposure.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
