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
S=C/'nce-kernel-noise-training-v1'
AUDIT=C/'nce-kernel-noise-checkpoint-audit-v1'
CODE=C/'nce-kernel-noise-training-code-v1'
BUDGETS={'original250k':[15,30,50,100,250,500,1000,2000],'density2m':[15,250,2000,16000]}
CASES=[f'{d}d-{k}-{r}' for d in [2,3] for k in ['native','student'] for r in ['low','high']]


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
    started=time.monotonic();guard()
    assert not (S/'result-audit.json').exists()
    summary,terminal,fitdone=read(S/'summary.json'),read(S/'terminal.json'),read(S/'fit-complete.json')
    assert summary['status']==terminal['status']==fitdone['status']=='complete'
    assert terminal['all_workers_exited'] and terminal['returncodes']=={'fit':0,'score':0}
    assert terminal['summary_sha256']==sha(S/'summary.json')
    for p in [S/'launch.json',S/'fit-launch.json',S/'score-launch.json',AUDIT/'launch.json']:
        assert exited(read(p)),p
    allstates=read(AUDIT/'complete.json');assert allstates['status']=='passed'
    assert len(allstates['all16_immutable_milestones'])==16
    plan,execution=read(S/'contract.json'),read(S/'execution.json')
    assert summary['contract_sha256']==execution['contract_sha256']==sha(S/'contract.json')
    assert [v['name'] for v in plan['cases']]==CASES
    assert plan['additional_updates']==100000 and plan['bootstrap_family_size']==234
    assert summary['bootstrap_family_size']==234 and summary['bootstrap_draws']==100000
    assert summary['bootstrap_seed']==2026101826 and summary['all_bootstrap_replicates_independently_replayed']
    for directory,digest in {str(CODE):execution['manifest_sha256'],**plan['dependency_manifests_sha256']}.items():
        folder=Path(directory);assert sha(folder/'manifest.json')==digest
        for name,value in read(folder/'manifest.json').items():assert sha(folder/name)==value
    for path,digest in plan['input_sha256'].items():guard();assert sha(path)==digest
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([v['store_row'] for v in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([v['row'] for v in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    values,records,milestones={},{},{}
    for d in [2,3]:
        for kind in ['direct300K','support4M']:
            path=(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy' if kind=='direct300K'
                  else C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy')
            folder=(C/f'native-local-cap-v1/control-{d}d' if kind=='direct300K'
                    else C/f'support4m-refinement-v2/scores/{d}d/affine')
            name=f'{d}d-{kind}';values[name],records[name]=load_scores(folder,metadata,sha(path))
    for name in CASES:
        for m in [50000,100000]:
            guard();folder=S/f'fits/{name}/u{m:06d}';target=S/f'scores/{name}/u{m:06d}'
            fit,score=read(folder/'complete.json'),read(target/'complete.json')
            state=read(AUDIT/f'{name}-u{m:06d}.json')
            assert state==allstates['all16_immutable_milestones'][f'{name}-u{m:06d}']
            assert state['case']['name']==name and state['milestone']==m
            assert state['status']=='passed' and state['receipt_sha256']==sha(folder/'complete.json')
            assert state['typed_state_sha256']==fit['typed_state_sha256']
            assert state['checkpoint_sha256']==sha(folder/'checkpoint.pt')==fit['checkpoint_sha256']
            assert state['checks']['all_model_parameter_optimizer_steps']==300000+m
            assert state['checks']['normalizer_optimizer_step']==m
            assert fit['completed_additional']==fit['milestone']==score['milestone']==m
            assert fit['binding']['contract_sha256']==sha(S/'contract.json')
            assert fit['case']['name']==score['case']['name']==name
            assert score['status']=='complete' and score['projection_audit']['status']=='passed'
            assert score['projection_audit']['milestone_receipt_sha256']==sha(folder/'complete.json')
            assert fit['all_movement_at_most5'] and fit['maximum_movement']<=5
            for filename,digest in fit['files'].items():assert sha(folder/filename)==digest
            for kind in (['bounded'] if m==50000 else ['bounded','raw']):
                coordinate=folder/('coordinates.f32.npy' if kind=='bounded' else 'evaluation-raw.f32.npy')
                actual,rec=load_scores(target/kind,metadata,sha(coordinate),sha(folder/'complete.json'))
                np.testing.assert_array_equal(actual,np.load(target/kind/'metrics.f64.npy'))
                assert sha(target/kind/'metrics.f64.npy')==score['results'][kind]['metrics_sha256']
                np.testing.assert_allclose(actual.mean(0),score['results'][kind]['mean'],atol=2e-14,rtol=0)
                if m==100000 and kind=='bounded':values[name],records[name]=actual,rec
            milestones[f'{name}-u{m:06d}']={'score_sha256':sha(target/'complete.json'),
                'fit_sha256':sha(folder/'complete.json'),'checkpoint_audit_sha256':sha(AUDIT/f'{name}-u{m:06d}.json')}
    for name,v in values.items():np.testing.assert_allclose(v.mean(0),summary['means'][name],atol=2e-14,rtol=0)
    expected=[];differences=[]
    def add(name,kind,terms,actual,**extra):
        expected.append({'name':name,'kind':kind,'terms':terms,**extra});differences.append(actual)
    for name in CASES:
        d=int(name[0])
        for control in ['direct300K','support4M']:
            add(name+'-vs-'+control,'candidate_control',{name:1,f'{d}d-{control}':-1},
                values[name]-values[f'{d}d-{control}'],case=name,control=control)
    for d in [2,3]:
        for ratio in ['low','high']:
            a,b=f'{d}d-student-{ratio}',f'{d}d-native-{ratio}'
            add(f'{d}d-student-minus-native-{ratio}','kernel',{a:1,b:-1},values[a]-values[b])
        for kernel in ['native','student']:
            a,b=f'{d}d-{kernel}-high',f'{d}d-{kernel}-low'
            add(f'{d}d-{kernel}-high-minus-low','noise',{a:1,b:-1},values[a]-values[b])
        sh,nh,sl,nl=[f'{d}d-{key}' for key in ['student-high','native-high','student-low','native-low']]
        add(f'{d}d-kernel-noise-interaction','interaction',{sh:1,nh:-1,sl:-1,nl:1},
            (values[sh]-values[sl])-(values[nh]-values[nl]))
    assert len(expected)==len(summary['contrasts'])==26
    boot=np.load(S/'bootstrap.f64.npy');assert boot.shape==(100000,234)
    assert sha(S/'bootstrap.f64.npy')==summary['bootstrap_sha256']
    interval=np.quantile(boot,[.025/234,1-.025/234],axis=0).T
    for i,(want,actual,diff) in enumerate(zip(expected,summary['contrasts'],differences)):
        for k,v in want.items():assert actual[k]==v
        np.testing.assert_allclose(diff.mean(0),actual['difference'],atol=2e-14,rtol=0)
        np.testing.assert_allclose(interval[i*9:i*9+9],actual['family95_intervals'],atol=2e-14,rtol=0)
        if want['kind']=='candidate_control':
            a,b=records[want['case']],records[f'{want["case"][0]}d-{want["control"]}']
            macro=min(float(np.min(np.asarray(a[p][cat][f])-b[p][cat][f]))
                for p in BUDGETS for cat in ['cohort_macro','continuity_cohort_macro'] for f in ['field','decade','type'])
            assert macro==actual['minimum_recall_and_continuity_cohort_macro_difference']
            threshold=.01 if want['control']=='direct300K' else .005
            means=diff.mean(0);ci=interval[i*9:i*9+9]
            check={'tight_gain_and_positive_family_intervals':bool(np.all(means[[0,4]]>=threshold) and np.all(ci[[0,4],0]>0)),
                'broader_recall_and_continuity_retained':bool(np.min(means[[1,2,3,5,6,7,8]])>=-.005),
                'recall_and_continuity_cohort_macros_retained':bool(macro>=-.01)}
            assert check==summary['screens'][want['case']][want['control']]
    for name in CASES:
        screen=summary['screens'][name]
        assert screen['all_movement_at_most5']
        assert screen['passes']==all(all(screen[c].values()) for c in ['direct300K','support4M'])
    result={'status':'passed','utc':now(),'summary_sha256':sha(S/'summary.json'),'terminal_sha256':sha(S/'terminal.json'),
        'contract_and_all_input_and_dependency_hashes_checked':True,'all16_milestones_and24_metric_outputs_reviewed':True,
        'checkpoint_audit_complete_sha256':sha(AUDIT/'complete.json'),'milestones':milestones,
        'all234_contrast_definitions_means_and_saved_intervals_recomputed':True,
        'all16_control_screens_and8_final_screens_recomputed':True,
        'bootstrap_replay':'Frozen scorer already explicitly replayed all100K draws; post-review independently validates contrast definitions, full input columns and saved intervals.',
        'seconds':time.monotonic()-started,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'source_sha256':sha(Path(__file__)),'workers_exited':True,'final_test_queries_used':False}
    with (S/'result-audit.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'status':'passed','seconds':result['seconds'],'audit_sha256':sha(S/'result-audit.json')}))


if __name__=='__main__':
    with threadpool_limits(limits=4):run()
