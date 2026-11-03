"""Prospective additional-control comparison; original affinity family is immutable."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'affinity-4m-control-v1'
CODE = C/'affinity-4m-control-code-v1'
PARENT = C/'affinity-scale-refinement-v1'
LEADER = C/'support4m-refinement-v2'
sys.path.insert(0,str(C/'priority-code-v1'))
sys.path.insert(0,str(C/'native-local-cap-code-v1'))
sys.path.insert(0,str(C/'native-init-tsne-audit-code-v1'))
from common import ROOT, sha256, write_json, disk_guard
from campaign_density_score import truth_arrays
from campaign_native_local_cap import BUDGETS
from audit_native_init_result import verify_metrics, explicit_bootstrap
from local_cap_geometry import paired_bootstrap

CASES = [('p30',2),('p30',3),('mean30_100',2),('mean30_100',3)]
METRICS = ['original_B15','original_B250','original_B2000','original_continuity',
           'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']


def read(p):
    return json.loads(Path(p).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def guard():
    assert shutil.disk_usage(C).free >= 150*2**30
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))*1024
    assert available >= 16*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 8*2**30
    deadline = 1792283067
    if (STUDY/'analysis-window.json').exists():
        deadline = min(deadline,read(STUDY/'analysis-window.json')['deadline_timestamp'])
    assert time.time() < deadline, 'Original campaign or additional-control analysis deadline'


def same_process(launch):
    p = Path(f'/proc/{launch["pid"]}/stat')
    try:
        fields = p.read_text().rsplit(')',1)[1].split()
    except FileNotFoundError:
        return False
    return fields[19] == str(launch['start_ticks']) and fields[0] != 'Z'


def qualify():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    plan,ex = read(STUDY/'contract.json'),read(STUDY/'execution.json')
    assert sha256(STUDY/'contract.json') == ex['contract_sha256']
    for directory,digest in {str(CODE):ex['manifest_sha256'],**plan['dependency_manifests_sha256']}.items():
        p=Path(directory)
        assert sha256(p/'manifest.json') == digest
        for name,value in read(p/'manifest.json').items():
            assert sha256(p/name) == value
    for path,value in plan['input_sha256'].items():
        guard()
        assert sha256(path) == value
    assert plan['cases'] == [[scale,d] for scale,d in CASES]
    assert plan['bootstrap_family_size']==36 and plan['bootstrap_seed']==2026101830
    return plan


def run():
    started=time.monotonic()
    plan=qualify()
    assert not (STUDY/'summary.json').exists()
    while True:
        guard()
        ready = all((PARENT/name).exists() for name in ['result-audit.json','score-launch.json','score-resource-complete.json'])
        if ready and not same_process(read(PARENT/'score-launch.json')):
            assert read(PARENT/'score-resource-complete.json')['worker_exited']
            break
        if (PARENT/'terminal.json').exists() and read(PARENT/'terminal.json')['status']!='complete':
            raise RuntimeError('Original affinity study failed before independently audited scores')
        write_json(STUDY/'progress.json',{'status':'waiting_for_original_affinity_score_exit','utc':now(),
            'scientific_dependency':'Original108-contrast family must complete its audit before the additional control is read.',
            'seconds_waiting':time.monotonic()-started})
        time.sleep(5)
    assert 1792283067-time.time() >= 600
    analysis_started=time.monotonic()
    write_json(STUDY/'analysis-window.json',{'utc':now(),'deadline_timestamp':min(time.time()+1500,1792283067),
        'maximum_analysis_seconds':1500,'parent_score_launch':read(PARENT/'score-launch.json'),
        'parent_score_process_exited':True,'waiting_seconds':analysis_started-started})
    summary,audit=read(PARENT/'summary.json'),read(PARENT/'result-audit.json')
    assert summary['status']=='complete' and audit['status']=='passed'
    assert audit['summary_sha256']==sha256(PARENT/'summary.json')
    assert summary['contract_sha256']==sha256(PARENT/'contract.json')
    assert summary['family_size']==108 and not summary['final_test_queries_used']
    assert [v['key'] for v in summary['comparisons']]==[f'{scale}-{d}d' for scale,d in CASES]
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
            'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    controls,control_records,control_audits={},{},{}
    values,records,witnesses,geometry={},{},{},{}
    for d in [2,3]:
        guard()
        path=LEADER/f'maps/{d}d/affine/coordinates.f32.npy'
        points=np.load(path)
        base=np.load(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy')
        assert np.all(np.linalg.norm(points.astype(np.float64)-base,axis=1)<=5)
        controls[d],control_records[d],control_audits[d]=verify_metrics(
            LEADER/f'scores/{d}d/affine',points,metadata,truths,guard)
    for scale,d in CASES:
        guard()
        key=f'{scale}-{d}d'
        write_json(STUDY/'progress.json',{'status':'verifying_existing_maps_and_metrics','utc':now(),'case':key})
        path=PARENT/f'maps/{key}/affine/coordinates.f32.npy'
        receipt=read(path.parent/'complete.json')
        assert receipt['status']=='complete' and receipt['contract_sha256']==sha256(PARENT/'contract.json')
        assert receipt['coordinate_sha256']==sha256(path) and receipt['geometry_screen_passed']
        points=np.load(path)
        assert points.shape==(2005000,d) and points.dtype==np.float32 and np.isfinite(points).all()
        base=np.load(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy')
        movement=np.linalg.norm(points.astype(np.float64)-base,axis=1)
        assert np.all(movement<=5)
        values[key],records[key],witnesses[key]=verify_metrics(PARENT/f'scores/{key}/affine',points,metadata,truths,guard)
        for panel in BUDGETS:
            bound=records[key][panel]['binding']
            assert bound['coordinate_sha256']==sha256(path)
            assert bound['map_receipt_sha256']==sha256(path.parent/'complete.json')
        np.testing.assert_allclose(values[key].mean(0),summary['means'][key]['affine'],atol=1e-14,rtol=0)
        geometry[key]={'all_rows_movement_at_most5':True,'maximum_movement':float(movement.max()),
            'coordinate_sha256':sha256(path),'map_receipt_sha256':sha256(path.parent/'complete.json')}
    delta=np.concatenate([values[f'{scale}-{d}d']-controls[d] for scale,d in CASES],axis=1)
    assert delta.shape==(5000,36)
    boot=paired_bootstrap(delta,100000,2026101830,guard)
    interval=np.quantile(boot,[.025/36,1-.025/36],axis=0).T
    # Independent per-column differences and explicit resampled row enumeration.
    independent=np.stack([values[f'{scale}-{d}d'][:,j]-controls[d][:,j]
                          for scale,d in CASES for j in range(9)],axis=1)
    np.testing.assert_array_equal(independent,delta)
    replay=explicit_bootstrap(independent,100000,2026101830,guard)
    np.testing.assert_allclose(boot,replay,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/36,1-.025/36],axis=0).T
    np.testing.assert_allclose(interval,replay_ci,atol=5e-14,rtol=0)
    comparisons=[]
    for i,(scale,d) in enumerate(CASES):
        key=f'{scale}-{d}d'
        mean=delta[:,9*i:9*i+9].mean(0);ci=interval[9*i:9*i+9]
        macro=min(float(np.min(np.asarray(records[key][panel][kind][field])-
                               control_records[d][panel][kind][field]))
                  for panel in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro']
                  for field in ['field','decade','type'])
        gain=all(mean[j]>=.005 and ci[j,0]>0 for j in [0,4])
        keep=all(mean[j]>=-.005 for j in [1,2,3,5,6,7,8]) and macro>=-.01
        original=next(v for v in summary['comparisons'] if v['key']==key)['passes_primary_controls_and_geometry']
        # Re-evaluate decisions from independently formed columns and intervals.
        im=independent[:,9*i:9*i+9].mean(0);ic=replay_ci[9*i:9*i+9]
        assert gain==bool(np.all(im[[0,4]]>=.005) and np.all(ic[[0,4],0]>0))
        assert keep==bool(np.min(im[[1,2,3,5,6,7,8]])>=-.005 and macro>=-.01)
        comparisons.append({'key':key,'dimension':d,'difference':mean.tolist(),'family95_intervals':ci.tolist(),
            'minimum_recall_and_continuity_cohort_macro_difference':macro,'tight_gain_passed':bool(gain),
            'retention_passed':bool(keep),'passes_new4M_comparison':bool(gain and keep),
            'passes_original_primary_family':bool(original),
            'passes_original_and_new4M':bool(original and gain and keep)})
    np.save(STUDY/'paired-query-differences.f64.npy',delta)
    np.save(STUDY/'bootstrap-differences.f64.npy',boot)
    write_json(STUDY/'summary.json',{'status':'complete','utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'parent_summary_sha256':sha256(PARENT/'summary.json'),'parent_audit_sha256':sha256(PARENT/'result-audit.json'),
        'metrics':METRICS,'comparisons':comparisons,'family_size':36,'bootstrap_draws':100000,'bootstrap_seed':2026101830,
        'candidate_means':{k:v.mean(0).tolist() for k,v in values.items()},
        'control_means':{str(k):v.mean(0).tolist() for k,v in controls.items()},
        'geometry':geometry,'seconds_including_wait':time.monotonic()-started,
        'analysis_seconds':time.monotonic()-analysis_started,
        'paired_differences_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),
        'scope':'Additional strongest-control family on reused development queries, registered before affinity quality. Not a pure affinity effect: compared with4M support, these candidates also differ in support size and numeric auto learning rate.',
        'original_control_and_family_unchanged':True,'final_test_queries_used':False})
    write_json(STUDY/'result-audit.json',{'status':'passed','utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'all36_contrasts_and4_screens_replayed':True,'bootstrap_max_absolute_difference':float(np.max(abs(boot-replay))),
        'candidate_metric_witnesses':witnesses,'control_metric_witnesses':control_audits,
        'maximum_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'new_training_or_projection':False,'final_test_queries_used':False})


if __name__=='__main__':
    def interrupt(*unused):
        raise InterruptedError('Own additional-control comparison interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    try:
        with threadpool_limits(limits=4):
            run()
        write_json(STUDY/'terminal.json',{'status':'complete','utc':now(),
            'summary_sha256':sha256(STUDY/'summary.json'),'audit_sha256':sha256(STUDY/'result-audit.json'),
            'final_test_queries_used':False})
    except BaseException:
        write_json(STUDY/'terminal.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'partial_outputs_retained':True,'final_test_queries_used':False})
        raise
