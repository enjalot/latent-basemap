"""Run only explicitly registered specs, respecting the campaign scheduler."""
from .common import *
from .scheduler_v3 import alive, process
from .operational import contract as effective_contract, CONTRACT
import fcntl
import subprocess
import time
import resource


def main():
    with (ROOT / '.controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        children = {}
        charge_path=ROOT/'accounting/controller.json'
        prior_cpu=read(charge_path)['cpu_seconds'] if charge_path.exists() else 0
        initial=resource.getrusage(resource.RUSAGE_SELF)
        initial_cpu=initial.ru_utime+initial.ru_stime
        last_report=0
        while True:
            if (ROOT/'reports/batch2-closeout-v1.json').exists():
                break
            for name, child in list(children.items()):
                if child.poll() is not None:
                    del children[name]
            states = {}
            contract=effective_contract()
            if datetime.now(timezone.utc) >= datetime.fromisoformat(contract['deadline_utc']):
                from .progress import refresh
                refresh()
                break
            for path in sorted((ROOT / 'queue').glob('*.json')):
                try:
                    item = read(path)
                except FileNotFoundError:
                    continue
                value = read(checked(item['spec']))
                name = value['id']
                folder = ROOT / 'jobs' / name
                if (folder / 'receipt.json').exists():
                    states[name] = read(folder / 'receipt.json')['status']
                    continue
                if (folder / 'state.json').exists():
                    state = read(folder / 'state.json')
                    if state['status'] == 'running' and (alive(state['controller']) or alive(state.get('child', {}))):
                        states[name] = 'running'
                        continue
                    if state['status'] != 'deferred':
                        states[name] = 'interrupted_requires_review'
                        continue
                if name in children:
                    states[name] = 'starting'
                    continue
                blocked = []
                for dependency in item['dependencies']:
                    if not isinstance(dependency,dict) or not isinstance(dependency.get('path'),str):
                        blocked.append('malformed_dependency_requires_review')
                        continue
                    dep = Path(dependency['path'])
                    if not dep.exists():
                        blocked.append('missing:' + str(dep))
                    elif dependency.get('status') is not None and read(dep).get('status') != dependency['status']:
                        blocked.append('unsuccessful:' + str(dep))
                    elif dependency.get('sha256') and sha(dep) != dependency['sha256']:
                        blocked.append('changed:' + str(dep))
                if blocked:
                    states[name] = {'waiting_for': blocked}
                    continue
                if (ROOT/'retired-queue'/(name+'.json')).exists():
                    states[name]='retired_before_launch'
                    continue
                with (ROOT / 'queue' / (name + '.scheduler.log')).open('ab', buffering=0) as log:
                    children[name] = subprocess.Popen(
                        [PYTHON, '-m', MODULE + '.scheduler_v3', '--spec', item['spec']['path']],
                        cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                states[name] = 'submitted'
                # Admission itself is serialized by the scheduler's flock.
            write(ROOT / 'controller.json', {**process(os.getpid()), 'updated_utc': now(),
                    'status': 'active', 'jobs': states, 'campaign': bind(CONTRACT)})
            usage=resource.getrusage(resource.RUSAGE_SELF)
            write(charge_path,dict(id='controller',category='preparation',card='shared',
                cpu_seconds=prior_cpu+usage.ru_utime+usage.ru_stime-initial_cpu,
                gpu_stage_seconds=0,basis='Measured controller-process CPU; scheduled numerical children have separate receipts.',updated_utc=now()))
            if time.monotonic()-last_report>60:
                from .progress import refresh
                refresh()
                last_report=time.monotonic()
            if datetime.now(timezone.utc) >= datetime.fromisoformat(effective_contract()['deadline_utc']):
                break
            time.sleep(20)


if __name__ == '__main__':
    main()
