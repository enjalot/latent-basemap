"""One durable queue for immutable task intents and independently frozen releases."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time
from common import H, guard, read, write, sha, now, identity
from run_study import active


def run(registry, folder):
    def stop(*_):
        raise InterruptedError('admission queue interrupted; scientific monitors remain independently bounded')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    folder.mkdir(exist_ok=False)
    release = Path(__file__).parent
    for name, digest in read(release/'manifest.json').items():
        assert sha(release/name) == digest
    write(folder/'controller.json', {'utc': now(), 'identity': identity(os.getpid()),
          'registry': str(registry), 'release_sha256': sha(release/'manifest.json'),
          'scope': 'Admission bookkeeping only; immutable task files may be added while active.'})
    tasks, processes, states = {}, {}, {}
    try:
        while True:
            contract = read(H/'contract.json')
            if time.time() >= contract['deadline_timestamp']:
                write(folder/'terminal.json', {'status': 'original_deadline_reached', 'utc': now(),
                      'tasks': states, 'note': 'Each admitted study has its own bounded deadline monitor.'})
                return
            guard()
            for path in sorted(registry.glob('*.json')):
                digest = sha(path)
                task = read(path)
                name = task['name']
                if name in tasks:
                    assert tasks[name]['intent_sha256'] == digest, 'never mutate admitted task intent'
                else:
                    assert name not in tasks
                    task['intent_sha256'] = digest
                    task['intent_path'] = str(path)
                    assert sha(Path(task['release'])/'manifest.json') == task['release_sha256']
                    tasks[name] = task
            for name, task in sorted(tasks.items(), key=lambda x: (x[1]['priority'], x[0])):
                target = H/name
                if (target/'terminal.json').exists():
                    terminal = read(target/'terminal.json')
                    states[name] = {'state': terminal['status'], 'terminal_sha256': sha(target/'terminal.json')}
                    continue
                if name in processes:
                    rc = processes[name].poll()
                    state = ('running' if (target/'launch.json').exists() else 'waiting_for_reservation_publication') if rc is None else 'controller_exited_without_terminal'
                    states[name] = {'state': state, 'returncode': rc}
                    continue
                assert not target.exists(), f'unowned preexisting study: {target}'
                deps = [H/x/'terminal.json' for x in task.get('after', [])]
                if any(p.exists() and read(p)['status'] != 'complete' for p in deps):
                    states[name] = {'state': 'blocked_by_failed_dependency'}
                    continue
                if not all(p.exists() for p in deps):
                    states[name] = {'state': 'waiting_for_dependencies'}
                    continue
                if any(p.poll() is None and not (H/n/'launch.json').exists() for n, p in processes.items()):
                    states[name] = {'state': 'waiting_for_reservation_publication'}
                    continue
                end = contract['deadline_timestamp'] if task.get('closeout') else contract['fit_cutoff_timestamp']
                if time.time()+task.get('minimum_seconds', 300) >= end:
                    states[name] = {'state': 'not_admitted_before_original_cutoff'}
                    continue
                live = active()
                cpu, ram = sum(x['threads'] for x in live), sum(x['rss_gib'] for x in live)
                if cpu+task['threads'] > 26 or ram+task['rss_gib'] > 96:
                    states[name] = {'state': 'waiting_for_resources', 'reserved_cpu': cpu, 'reserved_RSS_gib': ram}
                    continue
                if task.get('gpu') and any(x['GPU'] for x in live):
                    states[name] = {'state': 'waiting_for_owned_GPU_stage'}
                    continue
                argv = [task['python'], '-u', str(Path(task['release'])/'run_study.py'),
                        '--name', name, '--script', task['script'], '--python', task['python'],
                        '--threads', str(task['threads']), '--rss-gib', str(task['rss_gib']),
                        '--seconds', str(task['seconds'])]
                if task.get('gpu'):
                    argv.append('--gpu')
                if task.get('closeout'):
                    argv.append('--closeout')
                if task.get('args'):
                    argv.extend(['--']+task['args'])
                with (folder/(name+'-controller.log')).open('x') as log:
                    process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                processes[name] = process
                states[name] = {'state': 'admitting', 'pid': process.pid}
                for _ in range(100):
                    if (target/'launch.json').exists() or process.poll() is not None:
                        break
                    time.sleep(.1)
                if not (target/'launch.json').exists() and process.poll() is None:
                    states[name] = {'state': 'waiting_for_reservation_publication', 'pid': process.pid}
                    break
            write(folder/'progress.json', {'status': 'accepting_immutable_tasks', 'utc': now(), 'tasks': states,
                  'intents': {name: x['intent_sha256'] for name, x in tasks.items()}})
            terminal_states = {'complete', 'failed_or_interrupted', 'blocked_by_failed_dependency',
                               'not_admitted_before_original_cutoff', 'controller_exited_without_terminal'}
            if time.time() >= contract['fit_cutoff_timestamp'] and all(s.get('state') in terminal_states for s in states.values()):
                write(folder/'terminal.json', {'status': 'all_registered_tasks_terminal_after_fit_cutoff',
                      'utc': now(), 'tasks': states})
                return
            time.sleep(5)
    except BaseException as exc:
        write(folder/'terminal.json', {'status': 'queue_interrupted_or_failed', 'utc': now(),
              'error': repr(exc), 'tasks': states, 'note': 'Admitted study monitors retain their own deadlines.'})
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--folder', type=Path, required=True)
    a = p.parse_args()
    run(a.registry, a.folder)
