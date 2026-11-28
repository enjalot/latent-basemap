"""Bounded one-core non-numerical infrastructure fixtures during controls.

Exact registered stdlib fixtures only: no model/sampler/scorer qualification.
"""
from .durable_common import *
import fcntl
import re
import shutil
import signal
import subprocess
import sys
import time


def allocated(path):
    total=0
    for p in Path(path).rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_blocks*512
        except FileNotFoundError:
            continue  # Concurrent fixture cleanup; prior sampled peak retained.
    return total


def rss(pid):
    try:
        for line in Path('/proc',str(pid),'status').read_text().splitlines():
            if line.startswith('VmRSS:'):return int(line.split()[1])*1024
    except FileNotFoundError:
        return 0
    return 0


def run(registration_path):
    # Only safe output identity validation precedes the charged transaction.
    registration_path=Path(registration_path)
    assert registration_path.is_absolute() and registration_path==registration_path.resolve()
    assert registration_path.parent==ROOT/'registrations'
    ident=registration_path.stem
    assert re.fullmatch(r'B-[a-zA-Z0-9][a-zA-Z0-9_.-]{0,110}',ident)
    charge=ROOT/'accounting'/(ident+'.json')
    receipt=ROOT/'reports'/(ident+'-run.json')
    report=ROOT/'reports'/(ident+'.json')
    log=ROOT/'reports'/(ident+'.log')
    temp=ROOT/'metadata-tests'/ident
    assert not charge.exists() and not receipt.exists(),'Every run needs a new identity'
    start=time.monotonic();child=None;reason=None;peak_rss=peak_temp=0;new_snapshots=[]
    registration_binding=None;guard=None;admission_guard=None;temp_created=False;concurrency_witness=None
    original_affinity=os.sched_getaffinity(0)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Metadata fixture work bound')))
    signal.alarm(120)
    try:
        os.sched_setaffinity(0,{max(os.sched_getaffinity(0))});os.nice(10)
        guard=(ROOT/'.metadata-budget.lock').open('a')
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from .architecture_resources import spending
        assert spending()['cpu_seconds']+140<=(240-8)*3600
        immutable(charge,dict(phase='B',bucket_id='reserve',category='nonnumerical_infrastructure_fixtures',cpu_seconds=140,
            gpu_stage_seconds=0,status='running_full_bound_charged',registration_path=str(registration_path),started_utc=now()))
        # Exclude new numerical admissions while reserving this one metadata
        # worker. Existing jobs keep running; this is not a controller restart.
        admission_guard=(ROOT/'.admission.lock').open('a')
        fcntl.flock(admission_guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not read(ROOT/'state.json')['phase_b_numerical_authorized'],'Migration fixtures precede B activation'
        active=[value for p in (ROOT/'jobs').glob('*/state.json') if (value:=read(p))['status']=='running']
        assert all(v['spec']['phase']=='A' for v in active),'No overlap with a B numerical tranche'
        assert sum(v['spec']['workers'] for v in active)+1<=4,'Metadata fixture has no free worker slot'
        assert sum(v['spec']['memory_gib'] for v in active)+.25<=32,'Metadata fixture has no reserved host space'
        occupied={c for v in active for c in v['cpu_affinity']}
        available=original_affinity-occupied
        assert available,'No distinct metadata affinity core'
        os.sched_setaffinity(0,{max(available)})
        concurrency_witness=dict(admission_lock_held_through_settlement=True,metadata_workers=1,metadata_host_gib=.25,
            selected_affinity=sorted(os.sched_getaffinity(0)),
            active=[dict(id=v['id'],workers=v['spec']['workers'],host_gib=v['spec']['memory_gib'],cpu_affinity=v['cpu_affinity']) for v in active],
            total_reserved_workers=1+sum(v['spec']['workers'] for v in active),
            total_reserved_host_gib=.25+sum(v['spec']['memory_gib'] for v in active))
        assert registration_path.stat().st_size<=128*1024
        registration_binding=bind(registration_path)
        registration=read(registration_path)
        assert registration['id']==ident and registration['status']=='registered'
        assert registration['scope']=='isolated_stdlib_metadata_fixtures' and registration['phase']=='B'
        assert registration['gpu_stage_seconds_cap']==0 and registration['runner']==bind(__file__)
        assert registration['workers']==registration['library_threads']==1
        assert registration['work_seconds_cap']==120 and registration['closure_seconds_cap']==20
        assert registration['host_bytes_cap']==256*1024**2 and registration['temporary_bytes_cap']==32*1024**2
        assert registration['temporary_directory']==str(temp) and temp==temp.resolve() and not temp.exists()
        assert registration['report']==str(report) and registration['receipt']==str(receipt) and registration['log']==str(log)
        assert len({str(report),str(receipt),str(log)})==3 and not report.exists() and not log.exists()
        for path in (report,receipt,log):assert path==path.resolve()
        allowed={MODULE+'.test_architecture_controller_v2':79,MODULE+'.test_architecture_qualification_runner_v3':2}
        module=registration['fixture_module']
        assert module in allowed and registration['expected_tests']==allowed[module]
        assert registration['argv']==['/usr/bin/python3','-B','-m',module,str(report)]
        sources=registration['sources'];expected=registration['report_source_bindings']
        assert len({b['path'] for b in sources})==len(sources)
        assert len({b['path'] for b in expected})==len(expected) and all(b in sources for b in expected)
        for source in sources:checked(source)
        assert min(shutil.disk_usage(v).free for v in ('/data','/data2'))>60*GIB+registration['temporary_bytes_cap']
        mkdir_durable(temp);temp_created=True
        for source in sources:
            path=ROOT/'code'/source['sha256']
            if path.exists():
                assert sha(path)==source['sha256'],'Changed content-addressed snapshot'
            else:
                mkdir_durable(path.parent)
                temporary=temp/(source['sha256']+'.snapshot')
                shutil.copyfile(source['path'],temporary)
                assert sha(temporary)==source['sha256']
                with temporary.open('rb') as stream:os.fsync(stream.fileno())
                os.replace(temporary,path);sync_directory(path.parent);sync_directory(temp)
                new_snapshots.append(bind(path))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',STRUCTURED_FIXTURE_TMPDIR=str(temp),TMPDIR=str(temp))
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS'):env[key]='1'
        with log.open('xb',buffering=0) as stream:
            child=subprocess.Popen(registration['argv'],cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                peak_rss=max(peak_rss,rss(os.getpid())+rss(child.pid));peak_temp=max(peak_temp,allocated(temp))
                assert peak_rss<=registration['host_bytes_cap'],'Metadata fixture host cap'
                assert peak_temp<=registration['temporary_bytes_cap'],'Metadata fixture temporary storage cap'
                assert min(shutil.disk_usage(v).free for v in ('/data','/data2'))>=60*GIB
                time.sleep(.1)
        assert child.returncode==0,'Fixture process failed; inspect registered log'
        result=read(report)
        assert result['status']=='passed' and result['failures']==[] and result['tests_run']==registration['expected_tests']
        assert result['source_bindings']==expected,'Fixture report does not bind exactly the registered tested sources'
        for source in sources:checked(source)
        checked(registration_binding)
    except BaseException as error:
        reason=type(error).__name__+': '+str(error)
    finally:
        elapsed=time.monotonic()-start
        signal.signal(signal.SIGALRM,lambda *_:os._exit(124));signal.alarm(18)
        if child is not None and child.poll() is None:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait(timeout=3)
        if temp_created and temp.exists():
            peak_temp=max(peak_temp,allocated(temp));shutil.rmtree(temp)
        write(charge,dict(phase='B',bucket_id='reserve',category='nonnumerical_infrastructure_fixtures',
            cpu_seconds=elapsed+20,gpu_stage_seconds=0,status='settled_with_bounded_finalization_allowance',
            registration=registration_binding,registration_path=str(registration_path),ended_utc=now(),
            basis='One shared-affinity core for complete preflight/fixture/monitor wall time plus20seconds; hard18second finalization. Failed work included.'))
        immutable(receipt,dict(status='passed' if reason is None else 'failed',reason=reason,registration=registration_binding,
            concurrency_witness=concurrency_witness,
            charge=bind(charge),report=bind(report) if report.exists() else None,peak_sampled_rss_bytes=peak_rss,
            peak_sampled_temporary_bytes=peak_temp,temporary_scope_retired=str(temp) if temp_created else None,
            new_source_snapshots=new_snapshots,
            measured_scope='RSS and temporary allocated bytes sampled every0.1seconds. Synthetic fixture sizes also statically bounded; no numerical working-set qualification.',
            completed_utc=now()))
        signal.alarm(0)
        if guard is not None:guard.close()
        if admission_guard is not None:admission_guard.close()
    return 0 if reason is None else 1


if __name__=='__main__':
    raise SystemExit(run(sys.argv[1]))
