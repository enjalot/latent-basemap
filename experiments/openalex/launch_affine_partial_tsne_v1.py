"""Review completed qualification, then admit and launch the frozen four endpoints."""
from datetime import datetime,timezone,timedelta
import hashlib,json,os
from pathlib import Path
import shutil,subprocess,time

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'affine-partial-tsne-v1';CODE=C/'affine-partial-tsne-code-v1'
def read(p):return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def write(p,value):
    with p.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
def exited(pid,ticks):
    p=Path(f'/proc/{pid}/stat')
    if not p.exists():return True
    f=p.read_text().rsplit(')',1)[1].split();return f[19]!=str(ticks) or f[0]=='Z'

def run():
    q=read(S/'qualification-complete.json');first=read(S/'qualification-first.json')
    terminal=read(S/'qualification-terminal.json');launch=read(S/'qualification-controller-launch.json')
    plan=read(S/'contract.json');ex=read(S/'execution.json')
    assert q['status']==first['status']=='passed' and terminal['status']=='complete'
    assert terminal['all_started_workers_reaped'] and len(terminal['workers'])==2
    assert exited(launch['pid'],launch['start_ticks'])
    for row in terminal['workers']:
        assert row['returncode']==0 and row['stop_reason'] is None and exited(row['pid'],row['start_ticks'])
    assert q['pid']!=first['pid']
    assert q['first_receipt_sha256']==sha(S/'qualification-first.json')
    assert q['affinities_receipt_sha256']==sha(S/'affinities/complete.json')
    assert ex['contract_sha256']==q['contract_sha256']==first['contract_sha256']==sha(S/'contract.json')
    assert ex['manifest_sha256']==q['manifest_sha256']==first['manifest_sha256']==sha(CODE/'manifest.json')
    for folder,digest in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        folder=Path(folder);assert sha(folder/'manifest.json')==digest
        for name,value in read(folder/'manifest.json').items():assert sha(folder/name)==value
    for path,value in plan['input_sha256'].items():assert sha(Path(path))==value
    for name,value in read(S/'affinities/complete.json')['files'].items():assert sha(S/'affinities'/name)==value
    for row in first['math_checks']:
        assert row['maximum_force_error']<1e-12 and row['maximum_finite_difference_error']<5e-9
    for d in ['2','3']:
        row=first['dimensions'][d]
        assert row['full_row_count']==2005000 and row['completed_updates']==2
        for field in ['frame_inversion_all4M_rows_passed','reference_unchanged',
                      'split_batch_and_reversed_order_passed','same_process4_vs2plus2_exact',
                      'full_input_pilot_updates_discarded']:assert row[field]
        assert all(q['resume_checks'][d].values())
    raw=sum(row['seconds_two_updates_including_final_error_evaluation']*25+row['setup_seconds']
            for row in first['dimensions'].values())
    forecast=raw*1.5+1500
    assert raw==q['raw_full50_step_both_dimensions_forecast_seconds']
    assert forecast==q['forecast_with50percent_margin20min_scoring5min_wrap_seconds']
    cutoff=datetime.fromisoformat('2026-10-18T00:24:27+00:00')
    now=datetime.now(timezone.utc);assert now.timestamp()+forecast<cutoff.timestamp() and raw*1.5<6000
    free=shutil.disk_usage(C).free
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    assert free>=154*2**30 and available>=16*2**30
    review={'status':'passed','utc':now.isoformat(),'qualification_sha256':sha(S/'qualification-complete.json'),
        'qualification_terminal_sha256':sha(S/'qualification-terminal.json'),
        'all_input_dependency_and_affinity_hashes_rechecked':True,'both_qualification_workers_exited':True,
        'registered_numerical_restart_and_full_input_timing_gates_passed':True,
        'forecast_including_margin_scoring_wrap_seconds':forecast,
        'forecast_completion_utc':(now+timedelta(seconds=forecast)).isoformat(),
        'free_disk_bytes':free,'available_host_bytes':available,'source_sha256':sha(Path(__file__)),
        'shared_storage_allocation_gib':4,'additional_reservation_gib':0,'GPU_used':False,
        'quality_scores_computed':False,'final_test_queries_used':False}
    write(S/'qualification-review.json',review)
    decision={'status':'admit_fixed_four_partial_placement_candidates','utc':now.isoformat(),**ex,
        'qualification_sha256':sha(S/'qualification-complete.json'),'review_sha256':sha(S/'qualification-review.json'),
        'dimensions':[2,3],'milestones':[10,50],'CPU_threads':4,'nice':10,
        'GPU_used':False,'final_test_queries_used':False}
    write(S/'decision.json',decision)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
             MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    with (S/'production-controller.log').open('x') as log:
        child=subprocess.Popen(['nice','-n','10',str(C/'tsne-env/bin/python'),str(CODE/'watch.py'),'production'],
            stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,cwd=CODE)
    receipt={'utc':datetime.now(timezone.utc).isoformat(),'pid':child.pid,
        'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
        **ex,'decision_sha256':sha(S/'decision.json')}
    write(S/'production-controller-launch.json',receipt)
    print(json.dumps({'launch':receipt,'forecast_completion_utc':review['forecast_completion_utc']}))

if __name__=='__main__':run()
