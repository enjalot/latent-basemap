"""Post-exit audit of all 16 checkpoints, 234 contrasts and eight promotion screens."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path('/data/openalex-denseon/20261012T073823Z')
C=ROOT/'research/fidelity-20261017'
S=C/'nce-weight-continuation-v1'
AUDIT=C/'nce-kernel-noise-checkpoint-audit-v1'
CODE=C/'nce-weight-continuation-code-v1'
BUDGETS={'original250k':[15,30,50,100,250,500,1000,2000],'density2m':[15,250,2000,16000]}
CASES=[f'{d}d-{k}-high-{s}' for d,k in [(2,'native'),(3,'student')] for s in ['constant500','loganneal500to9']]


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def exited(launch):
    p=Path(f'/proc/{launch["pid"]}/stat')
    if not p.exists():return True
    f=p.read_text().rsplit(')',1)[1].split()
    return f[19]!=str(launch['start_ticks']) or f[0]=='Z'
def guard():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and time.time()<1792283067
    assert shutil.disk_usage(C).free>=150*2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*2**30


def load_scores(folder,metadata,coordinate_hash,fit_hash=None):
    columns=[];records={}
    for panel,budgets in BUDGETS.items():
        guard();target=folder/panel;record=read(target/'score.json')
        assert record['status']=='complete' and not record['final_test_queries_used']
        assert record['queries']==5000 and record['budgets']==budgets
        assert record['references']==(250000 if panel=='original250k' else 2000000)
        assert record['binding']['coordinate_sha256']==coordinate_hash
        if fit_hash is not None:assert record['binding']['fit_receipt_sha256']==fit_hash
        recall,cont=np.load(target/'recall.f64.npy'),np.load(target/'continuity.f64.npy')
        assert recall.shape==(5000,len(budgets)) and cont.shape==(5000,)
        assert np.isfinite(recall).all() and np.isfinite(cont).all()
        assert sha(target/'recall.f64.npy')==record['recall_sha256']
        assert sha(target/'continuity.f64.npy')==record['continuity_sha256']
        np.testing.assert_allclose(recall.mean(0),record['recall'],atol=2e-14,rtol=0)
        np.testing.assert_allclose(cont.mean(),record['continuity'],atol=2e-14,rtol=0)
        for field in ['field','decade','type']:
            labels=[v[field] or 'unknown' for v in metadata]
            groups=[[i for i,label in enumerate(labels) if label==g] for g in sorted(set(labels))]
            groups=[g for g in groups if len(g)>=20]
            np.testing.assert_allclose(np.mean([recall[g].mean(0) for g in groups],axis=0),
                record['cohort_macro'][field],atol=2e-14,rtol=0)
            np.testing.assert_allclose(np.mean([cont[g].mean() for g in groups]),
                record['continuity_cohort_macro'][field],atol=2e-14,rtol=0)
        for k in ([15,250,2000] if panel=='original250k' else budgets):columns.append(recall[:,budgets.index(k)])
        columns.append(cont);records[panel]=record
    return np.stack(columns,axis=1),records


def run():
    started=time.monotonic();guard();out=S/'post-completion-review-v1.json';assert not out.exists()
    summary,terminal,audit=read(S/'summary.json'),read(S/'terminal.json'),read(S/'result-audit.json')
    assert summary['status']==terminal['status']=='complete' and audit['status']=='passed'
    assert terminal['all_workers_exited'] and terminal['returncodes']=={'fit':0,'score':0}
    assert terminal['summary_sha256']==audit['summary_sha256']==sha(S/'summary.json')
    for fn in ['launch.json','fit-launch.json','score-launch.json']:assert exited(read(S/fn))
    plan,ex=read(S/'contract.json'),read(S/'execution.json')
    assert summary['contract_sha256']==ex['contract_sha256']==sha(S/'contract.json')
    assert [v['name'] for v in plan['cases']]==CASES
    assert summary['bootstrap_family_size']==126 and summary['bootstrap_seed']==2026101840
    assert summary['bootstrap_draws']==100000 and summary['all_bootstrap_replicates_independently_replayed']
    for folder,h in {str(CODE):ex['manifest_sha256'],**plan['dependency_manifests_sha256']}.items():
        folder=Path(folder);assert sha(folder/'manifest.json')==h
        for fn,value in read(folder/'manifest.json').items():assert sha(folder/fn)==value
    for p,h in plan['input_sha256'].items():guard();assert sha(p)==h
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([v['store_row'] for v in metadata],np.arange(250000,255000))
    values,records,milestones={},{},{}
    for d,kernel in [(2,'native'),(3,'student')]:
        for control in ['direct300K','support4M','matchedParent100K']:
            if control=='direct300K':
                key=f'{d}d-{control}';path=C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy';folder=C/f'native-local-cap-v1/control-{d}d'
            elif control=='support4M':
                key=f'{d}d-{control}';path=C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy';folder=C/f'support4m-refinement-v2/scores/{d}d/affine'
            else:
                key=f'{d}d-{kernel}-high';path=C/f'nce-kernel-noise-training-v1/fits/{key}/u100000/coordinates.f32.npy';folder=C/f'nce-kernel-noise-training-v1/scores/{key}/u100000/bounded'
            values[key],records[key]=load_scores(folder,metadata,sha(path))
    import importlib.util
    spec=importlib.util.spec_from_file_location('continuation_checkpoint_audit',CODE/'checkpoint_audit.py')
    # The frozen auditor imports common only; bind its qualified directory before import.
    import sys
    sys.path.insert(0,str(CODE));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    import torch
    final_generators={}
    for case in plan['cases']:
        name=case['name']
        for m in [150000,200000]:
            guard();folder=S/f'fits/{name}/u{m:06d}';target=S/f'scores/{name}/u{m:06d}'
            fit,score=read(folder/'complete.json'),read(target/'complete.json')
            actual_audit=module.audit_milestone(folder,case)
            for k in ['checkpoint_sha256','typed_state_sha256','checks']:
                assert actual_audit[k]==score['checkpoint_audit'][k]
            assert actual_audit['checks']['original_model_optimizer_step']==300000+m
            assert actual_audit['checks']['normalizer_optimizer_step']==m
            assert fit['completed_additional']==fit['milestone']==score['milestone']==m
            assert fit['study_additional_updates']==m-100000
            assert fit['binding']['contract_sha256']==sha(S/'contract.json')
            assert fit['all_movement_at_most5'] and fit['maximum_movement']<=5
            for fn,h in fit['files'].items():assert sha(folder/fn)==h
            for kind in (['bounded'] if m==150000 else ['bounded','raw']):
                coordinate=folder/('coordinates.f32.npy' if kind=='bounded' else 'evaluation-raw.f32.npy')
                actual,rec=load_scores(target/kind,metadata,sha(coordinate),sha(folder/'complete.json'))
                np.testing.assert_array_equal(actual,np.load(target/kind/'metrics.f64.npy'))
                assert sha(target/kind/'metrics.f64.npy')==score['results'][kind]['metrics_sha256']
                np.testing.assert_allclose(actual.mean(0),score['results'][kind]['mean'],atol=2e-14,rtol=0)
                if m==200000 and kind=='bounded':values[name],records[name]=actual,rec
            if m==200000:
                saved=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
                final_generators[name]=saved['generator'];del saved
            milestones[f'{name}-u{m:06d}']={'fit_sha256':sha(folder/'complete.json'),'score_sha256':sha(target/'complete.json'),
                'checkpoint_sha256':actual_audit['checkpoint_sha256'],'independent_state_audit':actual_audit}
    for d,k in [(2,'native'),(3,'student')]:
        assert torch.equal(final_generators[f'{d}d-{k}-high-constant500'],final_generators[f'{d}d-{k}-high-loganneal500to9'])
    for name,value in values.items():np.testing.assert_allclose(value.mean(0),summary['means'][name],atol=2e-14,rtol=0)
    expected=[];differences=[]
    for case in plan['cases']:
        name=case['name'];d=case['dimension']
        for control in ['direct300K','support4M','matchedParent100K']:
            parent=case['parent'] if control=='matchedParent100K' else f'{d}d-{control}'
            expected.append({'name':name+'-vs-'+control,'kind':'candidate_control','case':name,'control':control,'terms':{name:1,parent:-1}})
            differences.append(values[name]-values[parent])
    for d,k in [(2,'native'),(3,'student')]:
        a,b=[f'{d}d-{k}-high-'+s for s in ['loganneal500to9','constant500']]
        expected.append({'name':f'{d}d-anneal-minus-constant','kind':'weight_schedule','terms':{a:1,b:-1}})
        differences.append(values[a]-values[b])
    assert len(expected)==len(summary['contrasts'])==14
    delta=np.concatenate(differences,axis=1)
    np.testing.assert_array_equal(delta,np.load(S/'paired-query-differences.f64.npy'))
    boot=np.load(S/'bootstrap.f64.npy');assert boot.shape==(100000,126)
    assert sha(S/'bootstrap.f64.npy')==summary['bootstrap_sha256']
    ci=np.quantile(boot,[.025/126,1-.025/126],axis=0).T
    for i,(want,got,diff) in enumerate(zip(expected,summary['contrasts'],differences)):
        for k,v in want.items():assert got[k]==v
        np.testing.assert_allclose(diff.mean(0),got['difference'],atol=2e-14,rtol=0)
        np.testing.assert_allclose(ci[i*9:i*9+9],got['family95_intervals'],atol=2e-14,rtol=0)
        if want['kind']=='candidate_control':
            case=next(v for v in plan['cases'] if v['name']==want['case']);control=want['control']
            parent=case['parent'] if control=='matchedParent100K' else f'{case["dimension"]}d-{control}'
            a,b=records[case['name']],records[parent]
            macro=min(float(np.min(np.asarray(a[p][cat][f])-b[p][cat][f]))
                for p in BUDGETS for cat in ['cohort_macro','continuity_cohort_macro'] for f in ['field','decade','type'])
            assert macro==got['minimum_recall_and_continuity_cohort_macro_difference']
            mean=diff.mean(0);interval=ci[i*9:i*9+9];threshold=.01 if control=='direct300K' else .005
            check={'tight_gain_and_positive_family_intervals':bool(np.all(mean[[0,4]]>=threshold) and np.all(interval[[0,4],0]>0)),
                'broader_recall_and_continuity_retained':bool(np.all(mean[[1,2,3,5,6,7,8]]>=-.005)),
                'recall_and_continuity_cohort_macros_retained':bool(macro>=-.01)}
            assert check==summary['screens'][case['name']][control]
    for name in CASES:
        screen=summary['screens'][name];assert screen['all_movement_at_most5']
        assert screen['passes']==all(all(screen[k].values()) for k in ['direct300K','support4M','matchedParent100K'])
    result={'status':'passed','utc':now(),'summary_sha256':sha(S/'summary.json'),'terminal_sha256':sha(S/'terminal.json'),
        'all8_checkpoint_states_and12_metric_outputs_rechecked':True,'all126_contrasts_and12_control_screens_recomputed':True,
        'paired_final_sampling_RNG_states_exact':True,'all_processes_actually_exited':True,'milestones':milestones,
        'bootstrap_scope':'Frozen scorer explicitly replayed all100K draws; this post-review checks all reconstructed columns and saved quantiles.',
        'source_sha256':sha(Path(__file__)),'seconds':time.monotonic()-started,'final_test_queries_used':False}
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'status':'passed','review':str(out),'seconds':result['seconds']}))

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
