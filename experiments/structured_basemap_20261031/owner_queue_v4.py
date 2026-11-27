"""Prioritize ready GPU tasks before filling the last shared CPU worker slot."""
import fcntl, os, resource, subprocess, sys, time, traceback
from pathlib import Path
from .owner_queue_v3 import base, admit
from .durable_common import ROOT, REPO, PYTHON, MODULE, bind, read, write, now
from .operations_b_v2 import THREAD_KEYS

RUN = ROOT / 'owner-execution'


def controller():
    accounting = ROOT / 'accounting' / 'owner-controller.json'
    prior_cpu = read(accounting)['cpu_seconds'] if accounting.exists() else 0
    with (RUN / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while read(ROOT / 'state.json')['goal_status'] == 'active':
            statuses = []
            # Keep each lane's original lexical order. All dependency/resource
            # checks still apply, so a waiting GPU consumer cannot block a fit.
            queue = sorted((RUN / 'queue').glob('*.json'), key=lambda p: (not read(p)['gpu'], p.name))
            for p in queue:
                spec = read(p); folder = RUN / 'jobs' / spec['id']
                if (folder / 'receipt.json').exists(): continue
                if (folder / 'state.json').exists() and read(folder / 'state.json')['status'] == 'running': continue
                unit = 'basemap-owner-' + spec['id'].lower().replace('_', '-')
                active_unit = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True).stdout.strip()
                if active_unit in ('active', 'activating'): continue
                try: admit(spec)
                except (BlockingIOError, RuntimeError, ValueError) as e:
                    statuses.append(dict(task=spec['id'], waiting=str(e))); continue
                command = ['systemd-run', '--user', '--unit=' + unit, '--property=Restart=no',
                    '--property=RuntimeMaxSec=' + str(spec['seconds'] + 60), '--property=TimeoutStopSec=25',
                    '--property=KillMode=control-group', '--property=Nice=19', '--property=CPUQuota=100%',
                    '--property=MemoryMax=' + str(int(spec['host_gib'] * base.GIB)), '--property=MemorySwapMax=0',
                    '--working-directory=' + str(REPO)]
                command += ['--setenv=' + k + '=1' for k in THREAD_KEYS]
                command += ['--setenv=PYTHONDONTWRITEBYTECODE=1', PYTHON, '-B', '-m', MODULE + '.owner_queue_v4', 'run', str(p)]
                launch = subprocess.run(command, capture_output=True, text=True)
                write(folder / 'launch.json', dict(command=command, returncode=launch.returncode,
                    stdout=launch.stdout, stderr=launch.stderr, utc=now()))
                break
            write(RUN / 'status.json', dict(updated_utc=now(), active=[v['spec']['id'] for v in base.active()],
                waiting=statuses, spent=base.spent(), process=bind(RUN / 'policy.json'),
                scheduling='Ready GPU first; lexical order within GPU/CPU lanes; original four shared workers and all limits.'))
            own = resource.getrusage(resource.RUSAGE_SELF); children = resource.getrusage(resource.RUSAGE_CHILDREN)
            write(accounting, dict(phase='B', cpu_seconds=prior_cpu + own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime,
                gpu_stage_seconds=0, basis='Measured owner controller CPU; workers settled separately.', updated_utc=now()))
            time.sleep(5)


if __name__ == '__main__':
    if sys.argv[1] == 'controller': controller()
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
