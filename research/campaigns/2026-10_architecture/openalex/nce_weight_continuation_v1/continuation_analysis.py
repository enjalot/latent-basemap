"""Fixed equal-dose architecture comparisons with a126-contrast development family."""
from common import *


def matched_name(case):
    return case['parent']


def control_key(case,control):
    return matched_name(case) if control=='matchedParent100K' else f'{case["dimension"]}d-{control}'


def analyze_family(metadata,truths,control_paths,cohort_difference,verify_metrics,paired_bootstrap,explicit_bootstrap):
    values,records,control_audits={},{},{}
    for d in [2,3]:
        for control in ['direct300K','support4M']:
            path,folder=control_paths(d,control)
            key=f'{d}d-{control}'
            values[key],records[key],control_audits[key]=verify_metrics(folder,np.load(path),metadata,truths,guard)
    for case in cases():
        key=matched_name(case)
        path,folder=control_paths(case['dimension'],'matchedParent100K',case['kernel'])
        receipt=read(folder.parent/'complete.json')
        assert receipt['milestone']==100000 and receipt['primary_endpoint']
        assert receipt['case']['name']==key and receipt['case']['m']==500.
        values[key],records[key],control_audits[key]=verify_metrics(folder,np.load(path),metadata,truths,guard)
        np.testing.assert_allclose(values[key].mean(0),receipt['results']['bounded']['mean'],atol=2e-14,rtol=0)
        name=case['name'];folder=STUDY/'scores'/name/'u200000/bounded'
        complete=read(folder.parent/'complete.json')
        assert complete['checkpoint_audit']['status']=='passed'
        assert sha256(folder/'metrics.f64.npy')==complete['results']['bounded']['metrics_sha256']
        values[name]=np.load(folder/'metrics.f64.npy')
        records[name]={p:read(folder/p/'score.json') for p in ['original250k','density2m']}
    contrasts=[]
    for case in cases():
        for control in ['direct300K','support4M','matchedParent100K']:
            contrasts.append({'name':case['name']+'-vs-'+control,'kind':'candidate_control',
                              'case':case['name'],'control':control,
                              'terms':{case['name']:1,control_key(case,control):-1}})
    for d,kernel in [(2,'native'),(3,'student')]:
        prefix=f'{d}d-{kernel}-high-'
        contrasts.append({'name':f'{d}d-anneal-minus-constant','kind':'weight_schedule',
                          'terms':{prefix+'loganneal500to9':1,prefix+'constant500':-1}})
    assert len(contrasts)*9==126
    delta=np.concatenate([sum(coef*values[key] for key,coef in row['terms'].items()) for row in contrasts],axis=1)
    assert delta.shape==(5000,126) and np.isfinite(delta).all()
    boot=paired_bootstrap(delta,100000,2026101840,guard)
    replay=explicit_bootstrap(delta,100000,2026101840,guard)
    np.testing.assert_allclose(boot,replay,atol=2e-14,rtol=0)
    interval=np.quantile(boot,[.025/126,1-.025/126],axis=0).T
    reference_interval=np.quantile(replay,[.025/126,1-.025/126],axis=0).T
    np.testing.assert_allclose(interval,reference_interval,atol=2e-14,rtol=0)
    np.save(STUDY/'bootstrap.f64.npy',boot)
    np.save(STUDY/'paired-query-differences.f64.npy',delta)
    for i,row in enumerate(contrasts):
        sl=slice(i*9,i*9+9)
        row['difference']=delta[:,sl].mean(0).tolist()
        row['family95_intervals']=interval[sl].tolist()
    screens={}
    for case in cases():
        checks={}
        for control,threshold in [('direct300K',.01),('support4M',.005),('matchedParent100K',.005)]:
            row=next(v for v in contrasts if v['kind']=='candidate_control' and v['case']==case['name'] and v['control']==control)
            difference=row['difference']
            cohort=cohort_difference(records[case['name']],records[control_key(case,control)])
            row['minimum_recall_and_continuity_cohort_macro_difference']=cohort
            checks[control]={'tight_gain_and_positive_family_intervals':all(difference[k]>=threshold and row['family95_intervals'][k][0]>0 for k in [0,4]),
                'broader_recall_and_continuity_retained':min(difference[k] for k in [1,2,3,5,6,7,8])>=-.005,
                'recall_and_continuity_cohort_macros_retained':cohort>=-.01}
        fit=read(STUDY/'fits'/case['name']/'u200000/complete.json')
        checks['all_movement_at_most5']=fit['all_movement_at_most5']
        checks['passes']=all(all(v.values()) if isinstance(v,dict) else v for v in checks.values())
        screens[case['name']]=checks
    # Recompute every contrast from independent per-metric query reductions, including all12 control screens.
    for index,row in enumerate(contrasts):
        mean=np.array([np.mean([sum(coef*values[key][q,metric] for key,coef in row['terms'].items())
                              for q in range(5000)]) for metric in range(9)])
        np.testing.assert_allclose(mean,row['difference'],atol=2e-14,rtol=0)
        if row['kind']=='candidate_control':
            case=next(v for v in cases() if v['name']==row['case'])
            control=row['control'];threshold=.01 if control=='direct300K' else .005
            ci=reference_interval[index*9:index*9+9]
            cohort_values=[]
            for panel in ['original250k','density2m']:
                for category in ['cohort_macro','continuity_cohort_macro']:
                    for field in ['field','decade','type']:
                        a=np.atleast_1d(records[case['name']][panel][category][field])
                        b=np.atleast_1d(records[control_key(case,control)][panel][category][field])
                        assert a.shape==b.shape
                        cohort_values += [float(x)-float(y) for x,y in zip(a,b)]
            expected={'tight_gain_and_positive_family_intervals':bool(np.all(mean[[0,4]]>=threshold) and np.all(ci[[0,4],0]>0)),
                'broader_recall_and_continuity_retained':bool(np.all(mean[[1,2,3,5,6,7,8]]>=-.005)),
                'recall_and_continuity_cohort_macros_retained':min(cohort_values)>=-.01}
            assert screens[case['name']][control]==expected
    import torch
    paired_sampling=[]
    for d,kernel in [(2,'native'),(3,'student')]:
        names=[f'{d}d-{kernel}-high-'+schedule for schedule in ['constant500','loganneal500to9']]
        a,b=[torch.load(STUDY/'fits'/name/'u200000/checkpoint.pt',map_location='cpu',weights_only=False) for name in names]
        assert torch.equal(a['generator'],b['generator'])
        assert a['completed_additional']==b['completed_additional']==200000
        paired_sampling.append({'dimension':d,'same_parent_and_final_sampling_generator_exact':True})
    result={'status':'complete','utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'bootstrap_family_size':126,'bootstrap_draws':100000,'bootstrap_seed':2026101840,
        'all_bootstrap_replicates_independently_replayed':True,'contrasts':contrasts,'screens':screens,
        'means':{k:v.mean(0).tolist() for k,v in values.items()},'control_metric_witness_audits':control_audits,
        'bootstrap_sha256':sha256(STUDY/'bootstrap.f64.npy'),
        'paired_query_differences_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'paired_sampling_checks':paired_sampling,
        'scope':'Exploratory reused5K development family, adaptively designed after smaller-model results.150K and final raw heads descriptive only. Parents selected adaptively after prior NCE results; unchanged learning rates and inherited optimizer state.',
        'final_test_queries_used':False,'full125M_projected':False}
    write_json(STUDY/'summary.json',result)
    write_json(STUDY/'result-audit.json',{'status':'passed','utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'all126_contrasts_and12_control_screens_recomputed':True,'all100K_bootstrap_draws_explicitly_replayed':True,
        'bootstrap_maximum_absolute_replay_difference':float(np.max(np.abs(boot-replay))),
        'all_four_final_checkpoint_audits_passed':True,'final_test_queries_used':False})
