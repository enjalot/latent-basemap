"""UNADMITTED controls-to-architecture transition and storage inventory.

No service launch, task admission, numerical computation, deletion or permission
change occurs here. The caller must stop the A service and heartbeat before
creating the final controls completion record and this transition inventory.
"""
from .durable_common import *
from . import operations_v2 as controls
from . import operations_b_v2 as architecture
from . import architecture_resources as resources
from . import architecture_admit_v2 as admission
from . import controls_inventory as control_inventory
from . import controls_inventory_checks as control_joins
from contextlib import contextmanager
import fcntl
import shutil
import signal
import stat
import subprocess
import shlex
import re
import sys
import time


FAMILIES = ['P1', 'P4', 'P2', 'P3', 'M4', 'M2', 'M1', 'M3']
UNITS = ['basemap-structured-20261031.service', 'basemap-structured-brief-20261031.timer',
         'basemap-structured-brief-20261031.service']
UNIT = Path('/home/enjalot/.config/systemd/user/basemap-structured-20261031.service')
METADATA_GROWTH = 64 * 1024**2


def passed(binding):
    value = read(checked(binding))
    assert value['status'] == 'passed' and not value['unresolved_material_objections']
    return value


@contextmanager
def quiescent():
    for unit in UNITS:
        status = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True, timeout=10)
        assert status.stdout.strip() in ('inactive', 'failed'), 'Stop controller and heartbeat before closure: ' + unit
    with (ROOT / '.controller.lock').open('a') as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with controls.locked('.admission.lock'), controls.locked('.state.lock'):
            for path in (ROOT / 'jobs').glob('*/state.json'):
                value = read(path)
                assert value['status'] != 'running'
                assert not controls.owned_group_alive(value) and not controls.alive(value.get('controller', {})), 'Live campaign worker: ' + str(path)
            for path in (ROOT / 'queue').glob('*/*.json'):
                spec = read(checked(read(path)['spec']))
                assert spec['phase'] == 'A', 'B queue exists before transition'
                assert (ROOT / 'jobs' / spec['id'] / 'receipt.json').exists(), 'Outstanding A work'
            yield


def controls_barrier(review_binding):
    review = passed(review_binding)
    completion = read(checked(review['completion']))
    assert completion['status'] == 'complete'
    inventory = read(checked(completion['inventory']))
    assert inventory['status'] == 'passed' and not inventory['errors'] and inventory['live_a_count'] == 0
    assert review['inventory'] == completion['inventory']
    assert inventory['auditor']==bind(control_inventory.__file__) and inventory['identity_checks']==bind(control_joins.__file__)
    assert inventory['registration']==bind(control_inventory.REG) and inventory['specification_manifest']==bind(control_inventory.MANIFEST)
    reg=read(control_inventory.REG)
    audit=control_inventory.Audit()
    terminal,barrier=control_joins.barrier(audit,reg,read(control_inventory.MANIFEST))
    assert not audit.errors and len(terminal)==169
    current_receipts=[bind(row[0]) for row in terminal]
    assert inventory['receipts']==current_receipts and len({b['path'] for b in current_receipts})==169
    assert inventory['completion_barrier']==inventory['final_work_barrier']==barrier
    assert completion['all_four_cells_and_required_analyses_complete'] is True
    expected={cell['id']:cell for cell in reg['cells']}
    assert len(expected)==4 and set(completion['cells'])==set(expected)
    assert len(inventory['fits'])==4 and {v['cell']['id'] for v in inventory['fits']}==set(expected)
    for ident,cell in expected.items():
        record=completion['cells'][ident]
        assert record['successful_updates']==650874 and record['status']=='complete' and record['actual_n']==2000000
        fit_binding=next(v['fit'] for v in inventory['fits'] if v['cell']['id']==ident)
        assert record['fit']==fit_binding
        fit=read(checked(fit_binding))
        assert fit['cell']==cell and fit['actual_n']==2000000 and fit['successful_updates']==650874
        assert fit['scientific_horizon_status']=='complete' and fit['inference_reload_exact']
        assert set(fit['inference_models'])=={'323102','650874'}
        assert record['inference_models']==fit['inference_models'] and record['resume']==fit['latest_resume_checkpoint']
    # Freeze every A cost, including failed qualification and administrative
    # closeout. The service must be stopped before this final manifest is made.
    actual = []
    for pattern in ('jobs/*/receipt.json', 'accounting/*.json'):
        for path in ROOT.glob(pattern):
            if read(path)['phase'] == 'A':
                actual.append(bind(path))
    assert sorted(actual, key=lambda b: b['path']) == sorted(completion['accounting_manifest'], key=lambda b: b['path']), 'A costs changed after independent closure'
    charged = controls.spending('A')
    assert charged == completion['resource_closure']['charged']
    assert charged['gpu_stage_seconds'] <= 16 * 3600 and charged['cpu_seconds'] <= 180 * 3600
    assert controls.retained_commitment('A') <= 6
    for binding in inventory['receipts']:
        receipt = read(checked(binding))
        assert receipt['status'] == 'complete' and receipt['phase'] == 'A'
    return completion, inventory


def file_signature(path):
    value = path.lstat()
    assert stat.S_ISREG(value.st_mode), 'Non-regular campaign file: ' + str(path)
    return dict(bytes=value.st_size, mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns,
                device=value.st_dev,inode=value.st_ino,allocated_bytes=value.st_blocks * 512)


def snapshot(preparation, invocation_charge, preparation_manifest_path, mandatory_a):
    b_files = {b['path']: b for b in preparation['phase_b_files']}
    assert len(b_files) == len(preparation['phase_b_files'])
    required={str(Path(m.__file__)) for m in (architecture,resources,admission)}|{str(Path(__file__)),str(DOCS/'architecture-preparation.md')}
    required|={str(p) for pattern in ('architecture*.json','architecture*.md','p1-preparation*.json','p1-preparation*.md') for p in (ROOT/'reviews').glob(pattern)}
    required|={str(p) for pattern in ('p1_*.py','architecture_*.py','operations_b_*.py') for p in RUNTIME.glob(pattern)}
    assert required<=set(b_files),'Known B preparation ownership omitted'
    assert not set(b_files)&mandatory_a,'B preparation cannot relabel mandatory A closure evidence'
    assert sys.dont_write_bytecode,'Use python -B for transition; unregistered bytecode writes are forbidden'
    for name, binding in b_files.items():
        path = checked(binding)
        assert path == path.resolve() and any(path.is_relative_to(root) for root in (ROOT, DOCS, RUNTIME))
        assert not path.is_relative_to(ROOT / 'phase-a') and not path.is_relative_to(ROOT / 'jobs')
    # These control-plane files intentionally change in B. All their bytes
    # are conservatively assigned to B, even if originally created during A.
    mutable = {str(ROOT / n) for n in ('state.json', 'execution.json', 'ledger.json')}
    allowed_shared={str(DOCS/n) for n in ('README.md','report.md','journal.md','questions.md','resources.md','qualification.md')}
    for binding in preparation['mutable_shared_files']:
        checked(binding)
        assert binding['path'] in allowed_shared,'A closure evidence cannot be declared mutable shared prose'
        mutable.add(binding['path'])
    a_files, protected, a_inodes, b_inodes = {}, {}, {}, {}
    for root in (ROOT, DOCS, RUNTIME):
        for path in sorted(root.rglob('*')):
            if path.is_symlink():
                raise AssertionError('Campaign symlink prevents unambiguous ownership: ' + str(path))
            if not path.is_file():
                continue
            signature = file_signature(path)
            info = path.stat()
            key = (info.st_dev, info.st_ino)
            is_b = str(path) in b_files or str(path) in mutable or path.is_relative_to(ROOT / 'phase-b') or path in (invocation_charge,preparation_manifest_path)
            if path.parent == ROOT / 'accounting' and read(path)['phase'] == 'B':
                assert str(path) in b_files or path == invocation_charge, 'Preexisting B accounting omitted from ownership manifest'
            if is_b:
                b_inodes[key] = signature['allocated_bytes']
            else:
                a_files[str(path)] = signature
                a_inodes[key] = signature['allocated_bytes']
                # Protect all frozen A evidence: code, receipts, registrations,
                # accounting and closeout records as well as numerical files.
                protected[str(path)] = dict(signature=signature, sha256=sha(path))
    # Shared hard links are conservatively attributed to both phases; no
    # deduplication can transfer an A obligation into uncharged storage.
    return dict(phase_a_files=a_files, protected_phase_a_files=protected,
                phase_a_closed_owned_bytes=sum(a_inodes.values()), phase_b_preexisting_bytes=sum(b_inodes.values()))


def _prepare(review_path, preparation_manifest_path, destination, *, charge_path):
    review_path=Path(review_path)
    preparation_manifest_path=Path(preparation_manifest_path)
    assert review_path.is_absolute() and review_path==review_path.resolve()
    assert preparation_manifest_path.is_absolute() and preparation_manifest_path==preparation_manifest_path.resolve()
    assert preparation_manifest_path.is_relative_to(ROOT/'registrations')
    destination = Path(destination)
    assert destination == destination.resolve() and destination.is_relative_to(ROOT / 'registrations') and not destination.exists()
    preparation = read(preparation_manifest_path)
    assert preparation['phase'] == 'B' and preparation['status'] == 'registered_preparation_ownership'
    with quiescent():
        completion, inventory = controls_barrier(bind(review_path))
        state = read(ROOT / 'state.json')
        assert not state['phase_b_numerical_authorized']
        mandatory_a={b['path'] for b in inventory['binding_checks']}
        mandatory_a|={b['path'] for b in completion['accounting_manifest']}
        mandatory_a|={str(Path(review_path)),completion['inventory']['path'],read(review_path)['completion']['path'],
                      str(control_inventory.REG),str(control_inventory.MANIFEST)}
        assert str(Path(preparation_manifest_path)) not in mandatory_a
        value = snapshot(preparation, charge_path,Path(preparation_manifest_path),mandatory_a)
        assert value['phase_a_closed_owned_bytes'] <= 6 * GIB
        assert value['phase_b_preexisting_bytes'] + METADATA_GROWTH <= resources.NON_TASK_RETAINED_GIB * GIB
        assert architecture.usage() + METADATA_GROWTH <= 12 * GIB
        free = {v: shutil.disk_usage(v).free for v in ('/data', '/data2')}
        assert free['/data']>=60*GIB and free['/data2']-METADATA_GROWTH>=60*GIB
        # Reconcile the retained A numerical bytes with the already passed
        # inventory; this is not a second scientific outcome analysis.
        verified = {b['path']: b for b in inventory['binding_checks'] if b['valid']}
        for path, value_ in value['protected_phase_a_files'].items():
            if path in verified:
                assert value_['sha256'] == verified[path]['observed_sha256']
        output=dict(schema='phase-b-storage-baseline-v1', status='prepared_pending_independent_transition_review',
            created_utc=now(), builder=bind(__file__), controls_review=bind(review_path), controls_completion=bind(checked(read(review_path)['completion'])),
            preparation_manifest=bind(preparation_manifest_path), free_bytes=free,metadata_growth_allowance_bytes=METADATA_GROWTH, **value)
        assert len(json.dumps(output).encode())*2<METADATA_GROWTH//2,'Baseline and atomic-copy bound'
        immutable(destination,output)
    return destination


def effective_service_configuration():
    properties=['ExecStart','FragmentPath','DropInPaths','NeedDaemonReload','WorkingDirectory','Environment',
                'KillMode','MemoryMax','CPUQuotaPerSecUSec','Restart','ExecCondition']
    result=subprocess.check_output(['systemctl','--user','show',UNITS[0],*[f'--property={p}' for p in properties]],text=True,timeout=10)
    config=dict(line.split('=',1) for line in result.splitlines())
    assert config['NeedDaemonReload']=='no' and config['FragmentPath']==str(UNIT)
    found=re.findall(r'argv\[\]=(.*?) ; ignore_errors=',config['ExecStart'])
    assert len(found)==1 and shlex.split(found[0])==[PYTHON,'-B','-m',MODULE+'.operations_b_v2','controller']
    assert config['WorkingDirectory']==str(REPO) and config['KillMode']=='control-group'
    assert config['MemoryMax']==str(32*GIB) and config['CPUQuotaPerSecUSec']=='4s' and config['Restart']=='on-failure'
    environment=dict(token.split('=',1) for token in shlex.split(config['Environment']))
    assert all(environment.get(k)=='1' for k in architecture.THREAD_KEYS)
    assert environment.get('PYTHONDONTWRITEBYTECODE')=='1'
    # Normalize dynamic pid/start/exit fields; retain exact argv and the
    # loaded condition text as reviewed for this inactive service.
    config['ExecStart']=shlex.split(found[0])
    config['drop_in_bindings']=[bind(path) for path in shlex.split(config['DropInPaths'])]
    return config


def _activate(review_path, *, charge_path):
    transition_binding = bind(review_path)
    transition = passed(transition_binding)
    assert transition['transition_source'] == bind(__file__)
    assert transition['controller_source'] == bind(architecture.__file__)
    assert transition['dispatch_source'] == bind(architecture.dispatch.__file__)
    assert transition['resource_policy_source'] == bind(resources.__file__)
    assert transition['admission_writer'] == bind(admission.__file__)
    assert bind(UNIT) == transition['installed_service_unit']
    assert effective_service_configuration()==transition['effective_service_configuration']
    controller_review = passed(transition['controller_review'])
    architecture.validate_controller_sources(controller_review)
    assert controller_review['dispatch_source'] == transition['dispatch_source']
    assert controller_review['controller_source'] == transition['controller_source']
    assert controller_review['resource_policy_source'] == transition['resource_policy_source']
    assert controller_review['admission_writer'] == transition['admission_writer']
    test = read(checked(controller_review['fault_tests']))
    assert test['status'] == 'passed' and test['failures'] == []
    for module in (architecture,resources,admission,architecture.dispatch):
        assert bind(module.__file__) in test['source_bindings']
    assert bind(__file__) in test['source_bindings']
    authority_review = passed(transition['architecture_authority_review'])
    authority = read(checked(transition['architecture_authority']))
    assert authority_review['resource_authority'] == transition['architecture_authority']
    assert authority['phase'] == 'B' and authority['status'] == 'registered'
    assert authority['non_task_retained_gib_cap']==resources.NON_TASK_RETAINED_GIB
    assert authority['required_initial_families'] == FAMILIES
    assert set(authority['mandatory_investigations']) == {'learned2_32', 'density_pair'}
    ledger = read(checked(authority['ledger']))
    assert Path(authority['ledger']['path']).is_relative_to(ROOT / 'registrations')
    assert ledger['budgets']['B'] == dict(gpu_stage_hours=48, cpu_core_hours=240, retained_gib=4, physical_gib=6,
                                        protected_closeout_cpu_core_hours=8, gpu_buckets=dict(breadth=19, depth=18, shared=6, reserve=5))
    assert authority['gpu_buckets_seconds'] == {k: v * 3600 for k, v in ledger['budgets']['B']['gpu_buckets'].items()}
    baseline = read(checked(transition['storage_baseline']))
    assert baseline['builder'] == bind(__file__)
    assert baseline['controls_review'] == transition['controls_review']
    checked(transition['architecture_decision_record'])
    receipt_path = ROOT / 'transitions' / 'phase-b-v1.json'
    with quiescent():
        completion, _ = controls_barrier(transition['controls_review'])
        for name, record in baseline['protected_phase_a_files'].items():
            assert file_signature(Path(name)) == record['signature'], 'A evidence changed after the baseline'
            assert sha(name)==record['sha256'],'A evidence bytes changed after the baseline'
        assert baseline['phase_a_closed_owned_bytes'] <= 6 * GIB
        b_bytes = 0
        seen = set()
        for root in (ROOT, DOCS, RUNTIME):
            for path in root.rglob('*'):
                assert not path.is_symlink()
                if not path.is_file():
                    continue
                info = path.stat()
                key = (info.st_dev, info.st_ino)
                if key not in seen and baseline['phase_a_files'].get(str(path)) != file_signature(path):
                    b_bytes += info.st_blocks * 512
                    seen.add(key)
        assert b_bytes + METADATA_GROWTH <= resources.NON_TASK_RETAINED_GIB * GIB, 'B metadata within its retained reserve, including prospective atomic copies'
        assert architecture.usage() + METADATA_GROWTH <= 12 * GIB
        assert shutil.disk_usage('/data').free>=60*GIB and shutil.disk_usage('/data2').free-METADATA_GROWTH>=60*GIB
        state = read(ROOT / 'state.json')
        if receipt_path.exists():
            assert read(receipt_path)['review'] == transition_binding
        else:
            immutable(receipt_path, dict(status='reviewed_transition_committed', phase='B', review=transition_binding,
                created_utc=now(), controls_completion=baseline['controls_completion'],
                architecture_authority=transition['architecture_authority'], storage_baseline=transition['storage_baseline']))
        state.update(phase='B_preparation', phase_a_complete=True, phase_b_numerical_authorized=True,
            controls_completion=baseline['controls_completion'], controls_review=transition['controls_review'],
            controller_review=transition['controller_review'], architecture_authority=transition['architecture_authority'],
            architecture_authority_review=transition['architecture_authority_review'], phase_b_storage_baseline=transition['storage_baseline'],
            architecture_decision_record=transition['architecture_decision_record'], phase_transition=bind(receipt_path),
            next_work='Qualify and admit complete architecture comparisons; all eight initial families and mandatory dimension/density remain registered.', updated_utc=now())
        write(ROOT / 'state.json', state)
    return receipt_path


def bounded(action, *args):
    """Charge preparation to B, never to the already closed A account."""
    assert action in ('prepare', 'activate')
    start = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Transition metadata bound')))
    signal.alarm(900)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    ident = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + str(os.getpid())
    charge = ROOT / 'accounting' / ('B-transition-' + action + '-' + ident + '.json')
    guard=None
    try:
        guard=(ROOT/'.metadata-budget.lock').open('a')
        # One metadata transaction at a time; contention halts without a
        # hidden wait or automatic retry. Keep this lock through settlement.
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (ROOT/'.admission.lock').open('a') as reservation_guard:
            fcntl.flock(reservation_guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert resources.spending()['cpu_seconds'] + 965 <= (240 - 8) * 3600
            immutable(charge, dict(phase='B', bucket_id='reserve', cpu_seconds=965, gpu_stage_seconds=0,
                status='running_full_bound_charged',basis='900second one-core complete setup/work bound plus65second finalization.',started_utc=now()))
        return globals()['_' + action](*args, charge_path=charge)
    finally:
        elapsed = time.monotonic() - start
        signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
        signal.alarm(60)
        write(charge, dict(phase='B', bucket_id='reserve', cpu_seconds=elapsed+65, gpu_stage_seconds=0,
                          status='settled_with_bounded_finalization_allowance', ended_utc=now(),
                          basis='One-core occupied metadata wall time plus65seconds; finalization hard stop60seconds. No task receipt charges this work.'))
        signal.alarm(0)
        if guard is not None:guard.close()


if __name__ == '__main__':
    print(bounded(*sys.argv[1:]))
