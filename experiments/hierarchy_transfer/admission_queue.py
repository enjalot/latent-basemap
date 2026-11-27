"""Lightweight durable admission queue; computation stays in bounded study monitors."""
import argparse
import os
from pathlib import Path
import subprocess
import time
from common import H, guard, read, write, sha, now, identity
from run_study import active


def run(config_path, folder):
    config = read(config_path)
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    release = Path(__file__).parent
    for name, digest in read(release/'manifest.json').items():
        assert sha(release/name) == digest
    write(folder/'controller.json', {'utc': now(), 'identity': identity(os.getpid()),
          'config': str(config_path), 'config_sha256': sha(config_path),
          'release_sha256': sha(release/'manifest.json'),
          'scope': 'Admission bookkeeping only; no fit/search/score in this process.'})
    processes = {}
    states = {}
    while True:
        guard()
        contract = read(H/'contract.json')
        for task in config['tasks']:
            name = task['name']
            target = H/name
            if (target/'terminal.json').exists():
                terminal = read(target/'terminal.json')
                states[name] = {'state': terminal['status'], 'terminal_sha256': sha(target/'terminal.json')}
                continue
            if name in processes:
                rc = processes[name].poll()
                states[name] = {'state': 'running' if rc is None else 'controller_exited_without_terminal', 'returncode': rc}
                continue
            if target.exists():
                raise RuntimeError(f'preexisting study not owned by this queue: {target}')
            dependencies = [H/x/'terminal.json' for x in task.get('after', [])]
            if any(p.exists() and read(p)['status'] != 'complete' for p in dependencies):
                states[name] = {'state': 'blocked_by_failed_dependency'}
                continue
            if not all(p.exists() for p in dependencies):
                states[name] = {'state': 'waiting_for_dependencies'}
                continue
            admission_end = contract['deadline_timestamp'] if task.get('closeout') else contract['fit_cutoff_timestamp']
            if time.time()+task.get('minimum_seconds', 300) >= admission_end:
                states[name] = {'state': 'not_admitted_before_original_cutoff'}
                continue
            live = active()
            cpu = sum(x['threads'] for x in live)
            ram = sum(x['rss_gib'] for x in live)
            if cpu+task['threads'] > 26 or ram+task['rss_gib'] > 96:
                states[name] = {'state': 'waiting_for_resources', 'reserved_cpu': cpu, 'reserved_RSS_gib': ram}
                continue
            argv = [task['python'], '-u', str(release/'run_study.py'), '--name', name,
                    '--script', task['script'], '--python', task['python'],
                    '--threads', str(task['threads']), '--rss-gib', str(task['rss_gib']),
                    '--seconds', str(task['seconds'])]
            if task.get('gpu'):
                argv.append('--gpu')
            if task.get('closeout'):
                argv.append('--closeout')
            if task.get('args'):
                argv.append('--')
                argv.extend(task['args'])
            with (folder/(name+'-controller.log')).open('x') as log:
                process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes[name] = process
            states[name] = {'state': 'admitting', 'pid': process.pid}
            # Do not admit another task until the monitor publishes its atomic reservation.
            for _ in range(50):
                if (target/'launch.json').exists() or process.poll() is not None:
                    break
                time.sleep(.1)
        write(folder/'progress.json', {'status': 'queue_active', 'utc': now(), 'tasks': states})
        terminal_states = {'complete', 'failed_or_interrupted', 'blocked_by_failed_dependency',
                           'not_admitted_before_original_cutoff', 'controller_exited_without_terminal'}
        if all(states.get(t['name'], {}).get('state') in terminal_states for t in config['tasks']):
            write(folder/'terminal.json', {'status': 'queue_finished', 'utc': now(), 'tasks': states,
                  'all_studies_complete': all(states[t['name']]['state']=='complete' for t in config['tasks'])})
            return
        time.sleep(5)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--folder', type=Path, required=True)
    a = p.parse_args()
    run(a.config, a.folder)
