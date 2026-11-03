"""Run only explicitly registered specs, respecting the campaign scheduler."""
from .common import *
from .scheduler import alive, process
import fcntl
import subprocess
import time


def main():
    with (ROOT / '.controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        children = {}
        while True:
            for name, child in list(children.items()):
                if child.poll() is not None:
                    del children[name]
            states = {}
            for path in sorted((ROOT / 'queue').glob('*.json')):
                item = read(path)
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
                with (ROOT / 'queue' / (name + '.scheduler.log')).open('ab', buffering=0) as log:
                    children[name] = subprocess.Popen(
                        [PYTHON, '-m', MODULE + '.scheduler', '--spec', item['spec']['path']],
                        cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                states[name] = 'submitted'
                # Admission itself is serialized by the scheduler's flock.
            write(ROOT / 'controller.json', {**process(os.getpid()), 'updated_utc': now(),
                    'status': 'active', 'jobs': states, 'campaign': bind(ROOT / 'campaign.json')})
            if datetime.now(timezone.utc) >= datetime.fromisoformat(read(ROOT / 'campaign.json')['deadline_utc']):
                break
            time.sleep(20)


if __name__ == '__main__':
    main()
