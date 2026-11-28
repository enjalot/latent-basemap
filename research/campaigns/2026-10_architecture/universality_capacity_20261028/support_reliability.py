"""Fixed U7 continuation: exact support distance versus existing risk features."""
from .common import *
from .jobs import spec,enqueue
from . import reliability,profiles,contrasts,support_distance
import numpy as np
import sys,time

REG=ROOT/'registrations/U7-exact-support-reliability-v1.json'


def register():
    from experiments.benchmark_20261019 import metrics
    assert not REG.exists()
    inputs=[__file__,reliability.__file__,profiles.__file__,contrasts.__file__,support_distance.__file__,metrics.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U7-exact-support-reliability-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs],
        parent=bind(reliability.REG),distance_registration=bind(support_distance.REG),
        plan_basis='U7 explicitly requests source distance to training support as an inference-time failure indicator. The original reliability screen used centroid distance as a coarse proxy; exact support distance now exists.',
        hypothesis='Weak original risk ordering may reflect an inadequate source-coverage proxy. Exact distance to the actual training support may improve fixed-recipe failure ordering; it may also add little after map geometry. This distinguishes predictive information, not a causal coverage mechanism.',
        exposed_evidence='All MONET full-horizon profiles and support-distance associations are development evidence already exposed before this continuation. OpenAlex outcomes may complete during the batch. This is a declared exploratory continuation, not an untouched confirmation test.',
        roster=[dict(dataset=ds,training_n=n,width=w,update=650874,reference='clean1M') for ds in ['monet','openalex'] for n,w in contrasts.CELLS],
        features={'nearest_support_only':'log(max(exact cosine distance to the model actual A1M or A4M support,1e-12))',
                  'combined_plus_support':'The four original map/coarse-source features plus the one exact-distance feature.',
                  'existing_combined':'Reuse the frozen original combined predictor and predictions without refitting.'},
        recipe='Standardize and fit Ridge(alpha=1) to 1-B15 using the same first512 calibration queries as the original screen. The next512 remain a calibration check; all4096dev queries are reported. No hyperparameter, feature-subset, threshold or model-cell selection. All eight cells and both new predictors remain in the report.',
        evaluation='Fixed10/25/50/75/90/100 percent retained query counts, predicted-risk ties by stable IDs. Report full six-budget profile, zero fractions, severity/tails, inverse-budget quantiles, and conditional2000family intervals on each retained subset. AUC/Spearman and their change from the original predictor are descriptive point estimates without significance claims.',
        uncertainty='Conditional query-family intervals for frozen predictors and selected subsets; no calibration-fit, neural fit, training-draw or simultaneous uncertainty. Differently selected subsets do not form a paired conditional-mean contrast.',
        costs='The exhaustive support-distance scan and original risk features are inherited dependencies already charged within this campaign. New fitting/evaluation CPU is charged separately. Exact-distance oracle quality does not establish a cheap service: full source-search state, per-query latency, approximate-distance substitution and cold access require separate measurement. Do not treat a batched offline scan average or RAM index reload as service latency.',
        stopping='One fixed recipe per registered predictor/cell. Abort on ID/family/role/source mismatch or nonfinite predictions. Do not tune after dev outcomes, replace gates, admit confirmation or claim a measured fallback.',
        forecast=dict(jobs=8,each_seconds=900,threads=2,host_gib=4,disk_gib=.02,total_gpu_hours=0,
            max_cpu_hours_including_controllers=8*(900+20)*3/3600,new_storage_gib=.16)))
    for ds in ['monet','openalex']:
        for n,w in contrasts.CELLS:
            name=f'{ds}-n{n}-w{w}'
            enqueue(spec('19g-support-reliability-'+name,MODULE+'.support_reliability',['run',ds,n,w],threads=2,memory=4,seconds=900,disk=.02,
                outputs=[ROOT/'support-reliability'/(name+'.json')],card='U7',experiment='UC-U7-exact-support-reliability-v1',registration=REG,sources=inputs),
                [dict(path=str(ROOT/'reliability'/(name+'.json')),status='complete'),
                 dict(path=str(ROOT/'reports'/f'support-distance-{ds}-v1.json'),status='complete')])


def run(ds,n,w):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019 import metrics
    n,w=int(n),int(w);started=time.monotonic();reg=read(REG)
    for binding in reg['sources']:checked(binding)
    name=f'{ds}-n{n}-w{w}';parentp=ROOT/'reliability'/(name+'.json');parent=read(parentp)
    old=np.load(checked(parent['per_query']));profile=read(checked(parent['profile']));arrays=dict(np.load(checked(profile['per_query'])))
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    dp=ROOT/'reports'/f'support-distance-{ds}-v1.json';dist=read(dp);a=np.load(checked(dist['arrays']))
    pos=a['query_pack_positions'].astype(np.int64);families=a['families'];ids=a['query_ids']
    assert np.array_equal(pos,np.r_[np.arange(*er['query_ranges']['calibration']),np.arange(*er['query_ranges']['dev'])])
    assert len(pos)==5120 and len(np.unique(pos))==len(pos)
    assert np.array_equal(ids,q['ids'][pos]) and np.array_equal(families,q['families'][pos])
    assert np.array_equal(old['query_ids'],q['ids']) and np.array_equal(arrays['query_ids'],q['ids'])
    assert np.array_equal(arrays['query_pack_positions'],np.arange(len(q['ids'])))
    assert np.array_equal(old['truth_risk'],1-arrays['recall'][:,0])
    distance=a['nearest_distance'][:,dist['support_sizes'].index(n)]
    assert np.all(np.isfinite(distance)) and np.min(distance)>=-1e-12
    x=np.c_[old['features'][pos],np.log(np.maximum(distance,1e-12))]
    assert x.shape==(5120,5) and np.all(np.isfinite(x))
    target=old['truth_risk'][pos];fit=np.arange(512);check=np.arange(512,1024);dev=np.arange(1024,5120)
    predictions={'existing_combined':old['combined'][pos]};models={}
    results={};base=profiles.subset(arrays,pos)
    with threadpool_limits(limits=2):
        for key,columns in [('nearest_support_only',[4]),('combined_plus_support',[0,1,2,3,4])]:
            mu=x[fit][:,columns].mean(0);scale=x[fit][:,columns].std(0);scale[scale==0]=1
            z=(x[:,columns]-mu)/scale;model=Ridge(alpha=1).fit(z[fit],target[fit]);risk=model.predict(z)
            assert np.all(np.isfinite(risk));predictions[key]=risk
            models[key]=dict(columns=columns,mean=mu.tolist(),scale=scale.tolist(),coefficient=model.coef_.tolist(),intercept=float(model.intercept_),alpha=1.)
        for key,risk in predictions.items():
            groups={}
            for group,ix in [('calibration_check',check),('dev',dev)]:
                zero=base['recall'][ix,0]==0;auc=float(roc_auc_score(zero,risk[ix])) if len(np.unique(zero))==2 else None
                rho=float(spearmanr(risk[ix],target[ix]).statistic)
                ordered=ix[np.lexsort((ids[ix],risk[ix]))];curve=[]
                for coverage in reliability.COVERAGES:
                    chosen=ordered[:max(1,round(len(ix)*float(coverage)))];sub=profiles.subset(base,chosen)
                    summary=metrics._summary(sub);summary['zero_recovery_fraction']=(sub['recall']==0).mean(0).tolist()
                    summary['recall_uncertainty']=profiles.mean_intervals(sub['recall'],families[chosen])
                    summary['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],matrix_orientation='quantile_by_target',quantiles=np.quantile(sub['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist())
                    curve.append(dict(requested_coverage=float(coverage),actual_coverage=len(chosen)/len(ix),retained_queries=len(chosen),profile=summary))
                groups[group]=dict(queries=len(ix),zero_recovery_auc=auc,risk_spearman=rho if np.isfinite(rho) else None,risk_coverage=curve,
                    random_retention_expected_mean_recall=base['recall'][ix].mean(0).tolist(),random_retention_expected_zero_fraction=(base['recall'][ix]==0).mean(0).tolist())
            results[key]=groups
        # Same inherited prediction, same frame: validate the baseline bridge.
        for group in ['calibration_check','dev']:
            expected=parent['results']['combined'][group]
            got=results['existing_combined'][group]
            assert got['zero_recovery_auc']==expected['zero_recovery_auc']
            for arow,brow in zip(got['risk_coverage'],expected['risk_coverage']):
                assert arow['retained_queries']==brow['retained_queries']
                assert np.allclose(arow['profile']['recall_uncertainty']['mean'],brow['mean_recall'],rtol=0,atol=1e-14)
    out=ROOT/'support-reliability';out.mkdir(exist_ok=True);ap=out/(name+'.npz')
    np.savez_compressed(ap,query_ids=ids,families=families,query_pack_positions=pos,features=x,truth_risk=target,**predictions)
    immutable(out/(name+'.json'),dict(status='complete',experiment_id=reg['experiment_id'],registration=bind(REG),dataset=ds,training_n=n,width=w,
        parent_predictor=bind(parentp),profile=parent['profile'],exact_distances=bind(dp),evaluation=bind(erp),per_query=bind(ap),predictors=models,results=results,
        role_counts=dict(calibration_fit=512,calibration_check=512,development=4096),inherited_baseline_predictions_and_profiles_identical=True,
        validity='Exact ID/family/role alignment and unchanged parent baseline passed. Predictors fitted only on the registered512calibration labels; all cells retained.',
        mechanism='Tests information from exact training-support distance beyond coarse regions and map crowding; no causal support intervention.',
        utility='Exploratory abstention ordering with explicit expensive-source dependency. No measured fallback or cheap serving path.',promotion='Not assessed; development outcomes were already exposed.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
