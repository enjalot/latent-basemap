"""Settle terminal systemd units before trusting saved running reservations.

An OOM can kill the supervisor before its finally block. Recover its measured
cgroup CPU and active interval once; never relaunch that same task implicitly.
"""
import fcntl
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from .owner_queue_v3 import base, admit
from .durable_common import ROOT, REPO, PYTHON, MODULE, bind, read, write, now
from .operations_b_v2 import THREAD_KEYS, COORD, coordinate

RUN = ROOT / 'owner-execution'
PROPERTIES = ('ActiveState', 'SubState', 'Result', 'MainPID',
              'ExecMainStartTimestampMonotonic', 'ExecMainExitTimestampMonotonic',
              'InactiveEnterTimestampMonotonic', 'CPUUsageNSec',
              'ExecMainExitTimestamp')


def terminal_account(state, unit, current_monotonic):
    """Pure reconciliation decision; missing counters remain unresolved."""
    if unit.get('ActiveState') not in ('failed', 'inactive'):
        return None
    if int(unit.get('MainPID', '0')):
        return None
    start = int(unit.get('ExecMainStartTimestampMonotonic', '0'))
    exit_time = int(unit.get('InactiveEnterTimestampMonotonic', '0'))
    cpu = int(unit.get('CPUUsageNSec', '18446744073709551615'))
    if not 0 < start <= exit_time or cpu >= 18446744073709551615:
        raise RuntimeError('Terminal unit lacks measured interval/CPU: ' + state['spec']['id'])
    spec = state['spec']
    return dict(schema='owner-measured-terminal-systemd-task-v1', id=spec['id'],
        phase='B', card_id=spec['card_id'], bucket_id=spec['bucket_id'], status='failed',
        reason='Supervisor ended without receipt; systemd result=' + unit.get('Result', 'unknown'),
        gpu_stage_seconds=(exit_time-start)/1e6 if spec['gpu'] else 0,
        charged_cpu_seconds=cpu/1e9, completed_utc=now(),
        actual_unit_exit=unit.get('ExecMainExitTimestamp'), systemd_terminal_evidence=unit,
        queue_idle_after_terminal_seconds=max(0., current_monotonic-exit_time/1e6),
        scientific_rejection=False,
        accounting='Measured complete cgroup CPU and conservative systemd active GPU interval. '
        'Kernel lease descriptors close at terminal exit. Subsequent stale queue blocking is '
        'reported as idle wall time, not fabricated active GPU or CPU. No automatic retry.')


def reconcile_terminal():
    findings = []
    with (RUN / 'admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in (RUN / 'jobs').glob('*/state.json'):
            state = read(path)
            if state['status'] != 'running' or (path.parent / 'receipt.json').exists():
                continue
            if Path('/proc/' + str(state.get('pid', -1))).exists():
                continue
            unit_name = 'basemap-owner-' + state['spec']['id'].lower().replace('_', '-') + '.service'
            result = subprocess.run(['systemctl', '--user', 'show', unit_name] +
                ['--property=' + key for key in PROPERTIES], capture_output=True, text=True, timeout=10)
            if result.returncode:
                findings.append(dict(task=state['spec']['id'], unresolved='Terminal unit metadata unavailable'))
                continue
            unit = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            try:
                receipt = terminal_account(state, unit, time.monotonic())
            except (ValueError, RuntimeError) as exc:
                findings.append(dict(task=state['spec']['id'], unresolved=str(exc)))
                continue
            if receipt is None:
                continue
            receipt['saved_running_state'] = bind(path)
            output = Path(state['spec']['output']) / 'result.json'
            receipt['partial_result'] = bind(output) if output.exists() else None
            write(path.parent / 'receipt.json', receipt)
            write(path, dict(state, status='failed', completed_utc=receipt['completed_utc']))
            if state['spec']['gpu'] and COORD.exists():
                current = read(COORD).get('current', [])
                if current and all(item['job_id'] == state['spec']['id'] for item in current):
                    coordinate()
            findings.append(dict(task=state['spec']['id'], settled=bind(path.parent / 'receipt.json')))
    return findings


def controller():
    accounting = ROOT / 'accounting' / 'owner-controller.json'
    prior_cpu = read(accounting)['cpu_seconds'] if accounting.exists() else 0
    with (RUN / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while read(ROOT / 'state.json')['goal_status'] == 'active':
            reconciled = reconcile_terminal()
            statuses = []
            queue = sorted((RUN / 'queue').glob('*.json'), key=lambda p: (not read(p)['gpu'], p.name))
            for path in queue:
                spec = read(path); folder = RUN / 'jobs' / spec['id']
                if (folder / 'receipt.json').exists(): continue
                if (folder / 'state.json').exists() and read(folder / 'state.json')['status'] == 'running': continue
                unit = 'basemap-owner-' + spec['id'].lower().replace('_', '-')
                status = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True).stdout.strip()
                if status in ('active', 'activating'): continue
                try: admit(spec)
                except (BlockingIOError, RuntimeError, ValueError) as exc:
                    statuses.append(dict(task=spec['id'], waiting=str(exc))); continue
                command = ['systemd-run', '--user', '--unit=' + unit, '--property=Restart=no',
                    '--property=RuntimeMaxSec=' + str(spec['seconds'] + 60), '--property=TimeoutStopSec=25',
                    '--property=KillMode=control-group', '--property=Nice=19', '--property=CPUQuota=100%',
                    '--property=MemoryMax=' + str(int(spec['host_gib'] * base.GIB)), '--property=MemorySwapMax=0',
                    '--working-directory=' + str(REPO)]
                command += ['--setenv=' + key + '=1' for key in THREAD_KEYS]
                command += ['--setenv=PYTHONDONTWRITEBYTECODE=1', PYTHON, '-B', '-m', MODULE + '.owner_queue_v5', 'run', str(path)]
                launch = subprocess.run(command, capture_output=True, text=True)
                write(folder / 'launch.json', dict(command=command, returncode=launch.returncode,
                    stdout=launch.stdout, stderr=launch.stderr, utc=now()))
                break
            write(RUN / 'status.json', dict(updated_utc=now(), active=[v['spec']['id'] for v in base.active()],
                waiting=statuses, spent=base.spent(), process=bind(RUN / 'policy.json'), terminal_reconciliation=reconciled,
                scheduling='Ready GPU first; separate lanes; terminal systemd units settled before reservations.'))
            own = resource.getrusage(resource.RUSAGE_SELF); children = resource.getrusage(resource.RUSAGE_CHILDREN)
            write(accounting, dict(phase='B', cpu_seconds=prior_cpu+own.ru_utime+own.ru_stime+children.ru_utime+children.ru_stime,
                gpu_stage_seconds=0, basis='Measured controller CPU; numerical workers settled separately.', updated_utc=now()))
            time.sleep(5)


if __name__ == '__main__':
    if sys.argv[1] == 'controller':
        controller()
    else:
        path = Path(sys.argv[2])
        try: base.supervise(path)
        except BaseException:
            spec = read(path); folder = RUN / 'jobs' / spec['id']
            if not (folder / 'receipt.json').exists():
                usage = resource.getrusage(resource.RUSAGE_SELF); children = resource.getrusage(resource.RUSAGE_CHILDREN)
                write(folder / 'receipt.json', dict(id=spec['id'], phase='B', card_id=spec['card_id'], bucket_id=spec['bucket_id'],
                    status='failed', reason=traceback.format_exc(), gpu_stage_seconds=0,
                    charged_cpu_seconds=usage.ru_utime+usage.ru_stime+children.ru_utime+children.ru_stime,
                    completed_utc=now(), scientific_rejection=False, scope='Supervisor setup failure before worker launch.'))
                write(folder / 'state.json', dict(status='failed', spec=spec, pid=os.getpid()))
            raise
